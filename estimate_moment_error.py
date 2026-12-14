"""Compare calibration moments and rank-214 reconstruction on disjoint reference blocks."""
from project_config import ROOT, OFFLINE, ALPACA_PATH, PTB_PATH, WIKITEXT_REVISION, checkpoint_path
import json
import math
import random
import statistics
from evaluate_plain_svd import RESULTS, ROOT, AutoModelForCausalLM, AutoTokenizer, load_dataset, torch


@torch.inference_mode()
def main(damping_scale=False):
    torch.set_num_threads(4)
    groups = {}
    calibration = {}
    for path in sorted(RESULTS.glob("factorial_cal*.json")):
        source = json.loads(path.read_bytes())
        protocol = source["protocol"]
        budget = protocol["calibration_sequences"]
        assert source["status"] == "completed" and protocol["rank"] == 214
        for row in source["rows"]:
            key = (budget, row["seed"])
            indices = calibration.setdefault(key, row["calibration_blocks"])
            assert indices == row["calibration_blocks"] and len(set(indices)) == budget
            groups.setdefault(key, []).append(row)
    assert len(groups) == 9 and all(len(group) == 4 for group in groups.values())
    rev = protocol["model_revision"]
    model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m", revision=rev, local_files_only=OFFLINE,
            torch_dtype=torch.float32, attn_implementation="eager").cuda().eval()
    tok = AutoTokenizer.from_pretrained("facebook/opt-125m", revision=rev, local_files_only=OFFLINE)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    tokens = tok("\n\n".join(ds["train"]["text"]), return_tensors="pt").input_ids[0]
    used = set().union(*calibration.values())
    reference = random.Random(271828).sample(sorted(set(range(len(tokens)//256))-used), 512)
    layers = model.model.decoder.layers

    def moments(indices):
        # q/k/v receive the same input; out_proj receives a different one.
        sums = torch.zeros(24, 768, 768, device="cuda")
        handles = []
        for i, layer in enumerate(layers):
            for j, module in enumerate((layer.self_attn.q_proj, layer.self_attn.out_proj)):
                def collect(_, inputs, slot=2*i+j):
                    x = inputs[0].reshape(-1, 768)
                    sums[slot].addmm_(x.T, x)
                handles.append(module.register_forward_pre_hook(collect))
        try:
            for ix in indices:
                model(tokens[256*ix:256*(ix+1)][None].cuda(), use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        return sums / (256*len(indices))

    def off(matrix):
        return matrix - matrix.diag().diag()

    if damping_scale:
        rows = []
        for (budget, seed), indices in sorted(calibration.items()):
            for slot, matrix in enumerate(moments(indices)):
                c = matrix.double().cpu()
                diagonal = c.diag()
                mean = diagonal.mean()
                for lam in (0, 0.3):
                    shrunk = (1-lam)*c + lam*diagonal.diag()
                    eig = torch.linalg.eigvalsh(shrunk)
                    for eps in (0.0001, 0.3):
                        shift = eps*mean
                        assert eig[0]+shift > 0
                        rows.append(dict(budget=budget, seed=seed, layer=slot//2,
                            input_type=("qkv","out")[slot%2], lam=lam, eps=eps,
                            diagonal_quantiles=torch.quantile(diagonal,torch.tensor([0.,0.1,0.5,0.9,1.],dtype=c.dtype)).tolist(),
                            mean_diag=mean.item(), shift=shift.item(),
                            shift_over_median=(shift/diagonal.median()).item(),
                            fraction_shift_exceeds_channel=(diagonal<shift).double().mean().item(),
                            condition_number=((eig[-1]+shift)/(eig[0]+shift)).item()))
            print("Damping scale",budget,seed,flush=True)
        assert len(rows)==864
        output=RESULTS/"damping_scale.json"
        temp=output.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(revision=rev, quantiles=[0,.1,.5,.9,1], rows=rows),allow_nan=False))
        temp.replace(output)
        return
    ref = moments(reference)
    rows = []
    for (budget, seed), cells in sorted(groups.items()):
        sample = moments(calibration[budget, seed])
        for cell in cells:
            lam, eps = cell["param"], cell["damping"]
            off_errors, weighted = [], []
            for i, layer in enumerate(layers):
                for j, names in enumerate((("q_proj","k_proj","v_proj"), ("out_proj",))):
                    c, target = sample[2*i+j], ref[2*i+j]
                    estimate = (1-lam)*c + lam*c.diag().diag()
                    off_errors.append((off(estimate-target).norm()/off(target).norm()).item())
                    estimate.diagonal().add_(eps*c.diag().mean())
                    chol = torch.linalg.cholesky(estimate)
                    for name in names:
                        w = getattr(layer.self_attn, name).weight
                        u, s, vt = torch.linalg.svd(w @ chol, full_matrices=False)
                        right = torch.linalg.solve_triangular(chol.T, vt[:214].T, upper=True).T
                        diff = w - (u[:,:214]*s[:214]) @ right
                        weighted.append((((diff@target)*diff).sum()/((w@target)*w).sum()).item())
            assert all(math.isfinite(x) and x>=0 for x in off_errors+weighted)
            rows.append(dict(budget=budget, seed=seed, lam=lam, eps=eps, off_errors=off_errors,
                             reconstruction=weighted, mean_off=statistics.mean(off_errors),
                             mean_reconstruction=statistics.mean(weighted), validation_nll=cell["validation"]["nll"]))
        print("Completed",budget,seed,flush=True)
    output = RESULTS / "estimation_error.json"
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(revision=rev, reference_seed=271828, reference_indices=reference,
        calibration=[dict(budget=b,seed=s,indices=v) for (b,s),v in calibration.items()], rows=rows)))
    tmp.replace(output)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--damping-scale",action="store_true")
    main(parser.parse_args().damping_scale)
