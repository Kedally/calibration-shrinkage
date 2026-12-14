"""Frozen post-recovery PTB evaluation. No tuning; custom OPT-tokenized protocol."""
from project_config import ROOT, OFFLINE, ALPACA_PATH, PTB_PATH, WIKITEXT_REVISION, checkpoint_path
import os, json, math, statistics, argparse, urllib.request
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--output', type=Path, required=True)
p.add_argument('--download', action='store_true')
p.add_argument('--factorial', action='store_true')
p.add_argument('--cal4-low-damping', action='store_true')
p.add_argument('--calibration-seed', type=int, default=0)
args = p.parse_args()
if args.output.exists():
    raise FileExistsError(args.output)
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    source = 'https://raw.githubusercontent.com/tomsercu/lstm/master/data/ptb.test.txt'
    path = PTB_PATH
    if not path.exists():
        if OFFLINE:
            raise FileNotFoundError('PTB is missing in offline mode; run prepare_data.py online first')
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = urllib.request.urlopen(source, timeout=90).read()
        assert len(raw) > 100000 and b'no it was' in raw[:100]
        tmp = path.with_suffix('.tmp')
        tmp.write_bytes(raw)
        tmp.replace(path)
    raw = path.read_bytes()
    text = '\n'.join((line.strip() for line in raw.decode('utf-8').splitlines()))
    folder = ROOT / 'results'
    names = ['alpaca_50k_seed0.json', 'alpaca_50k_seed1.json', 'alpaca_50k_seed2_retry_20261121_135148.json']
    if args.factorial:
        names = [f'factorial_50k_seed{i}.json' for i in range(3)]
    if args.cal4_low_damping:
        assert not args.factorial
        names = [f'cal4_low_50k_seed{args.calibration_seed}.json']
    refs = [json.loads((folder / n).read_text()) for n in names]
    assert all((d['status'] == 'completed' for d in refs))
    if args.cal4_low_damping:
        src = refs[0]
        assert src['protocol']['calibration_sequences'] == 4 and src['protocol']['seeds'] == [args.calibration_seed]
        assert {(r['selected_param'], r['selected_damping']) for r in src['final']} == {(0, 0.0001), (0.3, 0.0001)}
    rev = refs[0]['protocol']['model_revision']
    tok = AutoTokenizer.from_pretrained('facebook/opt-125m', revision=rev, local_files_only=OFFLINE)
    ids = tok(text, return_tensors='pt').input_ids[0]
    nblocks = len(ids) // 256
    assert nblocks > 0
    model = AutoModelForCausalLM.from_pretrained('facebook/opt-125m', revision=rev, local_files_only=OFFLINE, torch_dtype=torch.float32, attn_implementation='eager').cuda().eval()
    owners = [(b.self_attn, n) for b in model.model.decoder.layers for n in ['q_proj', 'k_proj', 'v_proj', 'out_proj']]
    report = {'status': 'running', 'protocol': {'dataset': 'preprocessed PTB test from tomsercu/lstm', 'url': source, 'text_processing': 'strip each line; join with newline; preserve literal <unk> and N', 'tokenizer_revision': rev, 'add_special_tokens': True, 'block_length': 256, 'blocks': nblocks, 'tail_tokens_dropped': len(ids) % 256, 'target_tokens': nblocks * 255, 'context': 'nonoverlapping blocks; context reset at each block; first token not scored', 'precision': 'FP32', 'attention': 'eager', 'source_results': names, 'scope': 'Frozen configurations at before recovery, after U and after V; exploratory stage analysis, no tuning; custom PTB protocol'}, 'rows': []}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2), encoding='utf-8')
        tmp.replace(args.output)

    def evaluate(label, seed, expected, checkpoint=None, stage='after_V'):
        assert sum((p.numel() for p in model.parameters())) == expected
        losses = []
        for i in range(nblocks):
            x = ids[i * 256:(i + 1) * 256][None].cuda()
            v = model(x, labels=x, use_cache=False).loss.item()
            assert math.isfinite(v)
            losses.append(v)
            if (i + 1) % 100 == 0:
                print('EVAL', label, seed, i + 1, '/', nblocks, flush=True)
        row = {'stage': stage, 'family': label, 'seed': seed, 'parameters': expected, 'block_nll': losses, 'nll': statistics.mean(losses), 'ppl': math.exp(statistics.mean(losses))}
        if args.cal4_low_damping and seed is not None:
            wiki_losses = []
            for i in range(128, 256):
                x = wt['test'][i * 256:(i + 1) * 256][None].cuda()
                wiki_losses.append(model(x, labels=x, use_cache=False).loss.item())
            assert all((math.isfinite(v) for v in wiki_losses))
            if stage == 'after_V':
                expected_losses = r['updated_test']['block_nll']
                assert len(expected_losses) == 128 and max((abs(a - b) for a, b in zip(wiki_losses, expected_losses))) < 1e-05
            row.update(wikitext_ppl=math.exp(statistics.mean(wiki_losses)), wikitext_block_nll=wiki_losses)
        if checkpoint:
            row.update(checkpoint=str(checkpoint.relative_to(ROOT)))
        report['rows'].append(row)
        save()
        print('FINAL', label, seed, stage, row['ppl'], flush=True)
    original = [getattr(o, n) for o, n in owners]
    previous = json.loads((folder / 'ptb_recovery_20261125_000808.json').read_text())
    assert previous['status'] == 'completed'
    assert previous['protocol']['blocks'] == nblocks

    def check_final():
        row = report['rows'][-1]
        old = next((v for v in previous['rows'] if v['family'] == row['family'] and v['seed'] == row['seed']))
        assert len(old['block_nll']) == len(row['block_nll'])
        error = max((abs(a - b) for a, b in zip(old['block_nll'], row['block_nll'])))
        assert error < 1e-05, error
        row['previous_run_max_nll_difference'] = error
        save()
    evaluate('dense', None, refs[0]['dense_params'], stage='dense')
    check_final()
    ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', revision=WIKITEXT_REVISION)
    wt = {k: tok('\n\n'.join(ds[k]['text']), return_tensors='pt').input_ids[0] for k in ['train', 'test']}

    def install(states, rank):
        assert len(states) == 48
        for (o, n), state in zip(owners, states):
            pair = torch.nn.Sequential(torch.nn.Linear(768, rank, bias=False), torch.nn.Linear(rank, 768))
            pair.load_state_dict(state, strict=True)
            assert all((torch.isfinite(v).all() for v in state.values()))
            setattr(o, n, pair.cuda().eval())
    for source_index, ref in enumerate(refs):
        seed = ref['protocol']['seeds'][0] if args.cal4_low_damping else source_index
        for (o, n), m in zip(owners, original):
            setattr(o, n, m)
        indices = ref['rows'][0]['calibration_blocks']
        assert all((r['calibration_blocks'] == indices for r in ref['rows']))
        moments = [torch.zeros(768, 768, device='cuda') for _ in owners]
        counts = [0] * 48

        def hook(j):

            def collect(m, a):
                x = a[0].detach().reshape(-1, 768)
                moments[j].add_(x.T @ x)
                counts[j] += len(x)
            return collect
        hooks = [m.register_forward_pre_hook(hook(j)) for j, m in enumerate(original)]
        try:
            for ix in indices:
                model(wt['train'][ix * 256:(ix + 1) * 256][None].cuda(), use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        for j in range(48):
            moments[j] /= counts[j]
        for r in ref['final']:
            rank = ref['protocol']['rank']
            states = []
            lam = r['selected_param'] if r['family'] == 'shrink' else 0
            eps = r['selected_damping']
            for m, c in zip(original, moments):
                cc = (1 - lam) * c + lam * torch.diag(c.diag()) + eps * c.diag().mean() * torch.eye(768, device='cuda')
                ll = torch.linalg.cholesky(cc)
                u, d, v = torch.linalg.svd(m.weight @ ll, full_matrices=False)
                left = u[:, :rank] * d[:rank]
                right = torch.linalg.solve_triangular(ll.T, v[:rank].T, upper=True).T
                states.append({'0.weight': right.contiguous().cpu(), '1.weight': left.contiguous().cpu(), '1.bias': m.bias.detach().cpu()})
            install(states, rank)
            losses = [model(wt['test'][i * 256:(i + 1) * 256][None].cuda(), labels=wt['test'][i * 256:(i + 1) * 256][None].cuda(), use_cache=False).loss.item() for i in range(128, 256)]
            error = max((abs(a - b) for a, b in zip(losses, r['test']['block_nll'])))
            assert len(losses) == len(r['test']['block_nll']) and error < 1e-05, error
            evaluate(r['family'], seed, r['updated_parameters'], stage='before')
            report['rows'][-1]['reconstruction_wikitext_max_nll_difference'] = error
            save()
            upath = folder / (Path(names[source_index]).stem + '_' + r['family'] + '_stage_U.pt')
            uc = torch.load(upath, map_location='cpu', weights_only=True)
            assert uc['stage'] == 'U'
            install(uc['factors'], rank)
            evaluate(r['family'], seed, r['updated_parameters'], upath, stage='after_U')
            ckpath = checkpoint_path(r['checkpoint'])
            ck = torch.load(ckpath, map_location='cpu', weights_only=True)
            assert ck['model_revision'] == rev and len(ck['factors']) == 48
            for (o, n), f in zip(owners, ck['factors']):
                pair = torch.nn.Sequential(torch.nn.Linear(768, ck['rank'], bias=False), torch.nn.Linear(ck['rank'], 768))
                pair[0].load_state_dict(f['right'], strict=True)
                pair[1].load_state_dict(f['left'], strict=True)
                assert all((torch.isfinite(v).all() for v in pair.state_dict().values()))
                setattr(o, n, pair.cuda().eval())
            label = r['family']
            if args.factorial:
                label = {'ridge': 'C', 'shrink': 'D'}[label]
                for row in report['rows'][-2:]:
                    row['family'] = label
                losses = []
                for i in range(128, 256):
                    x = wt['test'][i * 256:(i + 1) * 256][None].cuda()
                    losses.append(model(x, labels=x, use_cache=False).loss.item())
                assert len(losses) == len(r['updated_test']['block_nll'])
                assert max((abs(a - b) for a, b in zip(losses, r['updated_test']['block_nll']))) < 1e-05
            evaluate(label, seed, r['updated_parameters'], ckpath)
            if not (args.factorial or args.cal4_low_damping):
                check_final()
    report['status'] = 'completed'
    save()
    print('COMPLETED', args.output, flush=True)
if __name__ == '__main__':
    main()
