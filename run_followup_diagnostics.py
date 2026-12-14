"""Post-recovery diagnostics and calibration-only lambda selection."""
from project_config import ROOT, OFFLINE, ALPACA_PATH, PTB_PATH, WIKITEXT_REVISION, checkpoint_path
import argparse
import json
import math
import random
from pathlib import Path
from evaluate_plain_svd import ROOT, RESULTS, AutoModelForCausalLM, AutoTokenizer, load_dataset, torch
parser = argparse.ArgumentParser()
parser.add_argument('task', choices=['alpaca', 'initialization', 'auto-lambda'])
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--smoke', action='store_true', help='Reduced execution check, excluded from final evidence')
parser.epilog = "Shared options: --cache-dir DIR --dataset-cache DIR --data-dir DIR --alpaca-path FILE --ptb-path FILE --offline (default: online, or HF_HUB_OFFLINE)."
args = parser.parse_args()
if args.output.exists():
    raise FileExistsError(args.output)

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    names = ['alpaca_50k_seed0.json', 'alpaca_50k_seed1.json', 'alpaca_50k_seed2_retry_20261121_135148.json']
    names += [f'factorial_50k_seed{i}.json' for i in range(3)]
    names += [f'cal4_low_50k_seed{i}.json' for i in range(3)]
    refs = [(name, json.loads((RESULTS / name).read_bytes())) for name in names]
    assert all((ref['status'] == 'completed' for _, ref in refs))
    revision = refs[0][1]['protocol']['model_revision']
    model = AutoModelForCausalLM.from_pretrained('facebook/opt-125m', revision=revision, local_files_only=OFFLINE, torch_dtype=torch.float32, attn_implementation='eager').cuda().eval()
    tok = AutoTokenizer.from_pretrained('facebook/opt-125m', revision=revision, local_files_only=OFFLINE)
    owners = [(layer.self_attn, name) for layer in model.model.decoder.layers for name in ['q_proj', 'k_proj', 'v_proj', 'out_proj']]
    original = [getattr(owner, name) for owner, name in owners]
    report = {'task': args.task, 'smoke': args.smoke, 'revision': revision, 'status': 'running', 'rows': []}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2, allow_nan=False))
        temp.replace(args.output)

    def restore():
        for (owner, name), module in zip(owners, original):
            setattr(owner, name, module)

    def install(states):
        for (owner, name), state in zip(owners, states):
            pair = torch.nn.Sequential(torch.nn.Linear(768, 214, bias=False), torch.nn.Linear(214, 768)).cuda()
            pair.load_state_dict(state)
            setattr(owner, name, pair.eval())

    def losses(blocks):
        return [model(x[None], labels=x[None], use_cache=False).loss.item() for x in blocks]

    def factors(moments, lam, eps):
        states = []
        for module, c in zip(original, moments):
            cc = (1 - lam) * c + lam * c.diag().diag() + eps * c.diag().mean() * torch.eye(768, device='cuda')
            chol = torch.linalg.cholesky(cc)
            u, s, v = torch.linalg.svd(module.weight @ chol, full_matrices=False)
            right = torch.linalg.solve_triangular(chol.T, v[:214].T, upper=True).T
            states.append({'0.weight': right, '1.weight': u[:, :214] * s[:214], '1.bias': module.bias})
        return states
    if args.task == 'alpaca':
        raw = (ALPACA_PATH).read_bytes()
        data = json.loads(raw)
        excluded = set()
        for _, ref in refs:
            for run in ref['final']:
                excluded.update(run['update_protocol']['sample_indices'])
        available = sorted(set(range(len(data))) - excluded)
        count = 4 if args.smoke else 256
        assert len(available) >= count
        indices = random.Random(314159).sample(available, count)
        blocks = []
        for i in indices:
            row = data[i]
            text = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n' + row['instruction']
            if row['input']:
                text += '\n\n### Input:\n' + row['input']
            text += '\n\n### Response:\n' + row['output'] + tok.eos_token
            blocks.append(tok(text, return_tensors='pt', max_length=512, truncation=True).input_ids[0].cuda())
        report.update(indices=indices, excluded_count=len(excluded), scoring='Full prompt and response; token-weighted NLL; max_length 512')
        weights = [len(b) - 1 for b in blocks]

        def evaluate(label):
            values = losses(blocks)
            nll = sum((a * b for a, b in zip(values, weights))) / sum(weights)
            report['rows'].append(dict(label=label, nll=nll, ppl=math.exp(nll), sample_nll=values, target_tokens=weights))
            save()
            print(label, math.exp(nll), flush=True)
        evaluate('dense')
        for name, ref in refs[:1] if args.smoke else refs:
            for run in ref['final'][:1] if args.smoke else ref['final']:
                for stage in ['U', 'V']:
                    path = RESULTS / f"{Path(name).stem}_{run['family']}_stage_{stage}.pt"
                    ck = torch.load(path, map_location='cpu', weights_only=True)
                    install(ck['factors'])
                    evaluate(f"{name}/{run['family']}/{stage}")
    else:
        ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', revision=WIKITEXT_REVISION)
        ids = {key: tok('\n\n'.join(ds[key]['text']), return_tensors='pt').input_ids[0] for key in ['train', 'validation', 'test']}

        def moments(indices):
            restore()
            sums = [torch.zeros(768, 768, device='cuda') for _ in original]
            handles = []
            for j, module in enumerate(original):

                def hook(_, inputs, slot=j):
                    x = inputs[0].reshape(-1, 768)
                    sums[slot].add_(x.T @ x)
                handles.append(module.register_forward_pre_hook(hook))
            try:
                for ix in indices:
                    model(ids['train'][ix * 256:(ix + 1) * 256][None].cuda(), use_cache=False)
            finally:
                for handle in handles:
                    handle.remove()
            return [c / (len(indices) * 256) for c in sums]
        if args.task == 'initialization':
            blocks = [ids['test'][i * 256:(i + 1) * 256].cuda() for i in range(128, 256)]
            for name, ref in refs[:1] if args.smoke else refs:
                c = moments(ref['rows'][0]['calibration_blocks'])
                for run in ref['final'][:1] if args.smoke else ref['final']:
                    initial = factors(c, run['selected_param'], run['selected_damping'])
                    install(initial)
                    values = losses(blocks)
                    error = max((abs(a - b) for a, b in zip(values, run['test']['block_nll'])))
                    assert len(values) == len(run['test']['block_nll']) and error < 1e-05, error
                    saved = torch.load(RESULTS / f"{Path(name).stem}_{run['family']}_stage_U.pt", map_location='cpu', weights_only=True)
                    metrics = []
                    for i, (a, b) in enumerate(zip(initial, saved['factors'])):
                        w0 = a['1.weight'] @ a['0.weight']
                        wu = b['1.weight'].cuda() @ b['0.weight'].cuda()
                        metrics.append(dict(projection=i, relative_weight_change=((wu - w0).norm() / w0.norm()).item(), initial_factor_ratio=(a['1.weight'].norm() / a['0.weight'].norm()).item(), after_U_factor_ratio=(b['1.weight'].norm() / b['0.weight'].norm()).item()))
                    report['rows'].append(dict(source=name, family=run['family'], max_nll_difference=error, metrics=metrics))
                    save()
                    print('Verified initialization', name, run['family'], flush=True)
        else:
            report['selection_protocol'] = 'Two-fold block CV; global lambda; epsilon=1e-4; equal-weight mean relative output error over 48 projections; select only on calibration blocks; validation PPL exploratory'
            sources = sorted(RESULTS.glob('factorial_cal*.json'))
            jobs = []
            for path in sources:
                ref = json.loads(path.read_bytes())
                for seed in [0, 1, 2]:
                    indices = next((r['calibration_blocks'] for r in ref['rows'] if r['seed'] == seed))
                    jobs.append((len(indices), seed, indices))
            for budget, seed, indices in jobs[:1] if args.smoke else jobs:
                folds = [indices[::2], indices[1::2]]
                cov = [moments(fold) for fold in folds]
                grid = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
                scores = []
                for lam in grid:
                    errors = []
                    for train, test in [(0, 1), (1, 0)]:
                        states = factors(cov[train], lam, 0.0001)
                        for module, state, target in zip(original, states, cov[test]):
                            diff = module.weight - state['1.weight'] @ state['0.weight']
                            errors.append(((diff @ target * diff).sum() / (module.weight @ target * module.weight).sum()).item())
                    scores.append(sum(errors) / len(errors))
                chosen = grid[min(range(len(grid)), key=lambda i: scores[i])]
                full = moments(indices)
                validation = {}
                for lam in sorted(set([0, 0.3, chosen])):
                    install(factors(full, lam, 0.0001))
                    values = losses([ids['validation'][i * 256:(i + 1) * 256].cuda() for i in range(80, 144)])
                    validation[str(lam)] = dict(nll=sum(values) / len(values), ppl=math.exp(sum(values) / len(values)))
                report['rows'].append(dict(budget=budget, seed=seed, indices=indices, folds=folds, grid=grid, scores=scores, selected_lambda=chosen, validation=validation))
                save()
                print('Selected', budget, seed, chosen, flush=True)
    report['status'] = 'completed'
    save()
    print('COMPLETED', args.output, flush=True)
if __name__ == '__main__':
    main()
