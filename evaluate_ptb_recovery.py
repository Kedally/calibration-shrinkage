"""Frozen post-recovery PTB evaluation. No tuning; custom OPT-tokenized protocol."""
from project_config import ROOT, OFFLINE, ALPACA_PATH, PTB_PATH, WIKITEXT_REVISION, checkpoint_path
import os, json, math, statistics, argparse, urllib.request
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--output', type=Path, required=True)
p.add_argument('--download', action='store_true')
args = p.parse_args()
if args.output.exists():
    raise FileExistsError(args.output)
import torch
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
    refs = [json.loads((folder / n).read_text()) for n in names]
    assert all((d['status'] == 'completed' for d in refs))
    rev = refs[0]['protocol']['model_revision']
    tok = AutoTokenizer.from_pretrained('facebook/opt-125m', revision=rev, local_files_only=OFFLINE)
    ids = tok(text, return_tensors='pt').input_ids[0]
    nblocks = len(ids) // 256
    assert nblocks > 0
    model = AutoModelForCausalLM.from_pretrained('facebook/opt-125m', revision=rev, local_files_only=OFFLINE, torch_dtype=torch.float32, attn_implementation='eager').cuda().eval()
    owners = [(b.self_attn, n) for b in model.model.decoder.layers for n in ['q_proj', 'k_proj', 'v_proj', 'out_proj']]
    report = {'status': 'running', 'protocol': {'dataset': 'preprocessed PTB test from tomsercu/lstm', 'url': source, 'text_processing': 'strip each line; join with newline; preserve literal <unk> and N', 'tokenizer_revision': rev, 'add_special_tokens': True, 'block_length': 256, 'blocks': nblocks, 'tail_tokens_dropped': len(ids) % 256, 'target_tokens': nblocks * 255, 'context': 'nonoverlapping blocks; context reset at each block; first token not scored', 'precision': 'FP32', 'attention': 'eager', 'source_results': names, 'scope': 'dense and post-recovery models only; no selection on PTB; custom subword protocol, not directly comparable to published PTB scores'}, 'rows': []}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2), encoding='utf-8')
        tmp.replace(args.output)

    def evaluate(label, seed, expected, checkpoint=None):
        assert sum((p.numel() for p in model.parameters())) == expected
        losses = []
        for i in range(nblocks):
            x = ids[i * 256:(i + 1) * 256][None].cuda()
            v = model(x, labels=x, use_cache=False).loss.item()
            assert math.isfinite(v)
            losses.append(v)
            if (i + 1) % 100 == 0:
                print('EVAL', label, seed, i + 1, '/', nblocks, flush=True)
        row = {'family': label, 'seed': seed, 'parameters': expected, 'block_nll': losses, 'nll': statistics.mean(losses), 'ppl': math.exp(statistics.mean(losses))}
        if checkpoint:
            row.update(checkpoint=str(checkpoint.relative_to(ROOT)))
        report['rows'].append(row)
        save()
        print('FINAL', label, seed, row['ppl'], flush=True)
    evaluate('dense', None, refs[0]['dense_params'])
    for seed, ref in enumerate(refs):
        for r in ref['final']:
            ckpath = checkpoint_path(r['checkpoint'])
            ck = torch.load(ckpath, map_location='cpu', weights_only=True)
            assert ck['model_revision'] == rev and len(ck['factors']) == 48
            for (o, n), f in zip(owners, ck['factors']):
                pair = torch.nn.Sequential(torch.nn.Linear(768, ck['rank'], bias=False), torch.nn.Linear(ck['rank'], 768))
                pair[0].load_state_dict(f['right'], strict=True)
                pair[1].load_state_dict(f['left'], strict=True)
                assert all((torch.isfinite(v).all() for v in pair.state_dict().values()))
                setattr(o, n, pair.cuda().eval())
            evaluate(r['family'], seed, r['updated_parameters'], ckpath)
    report['status'] = 'completed'
    save()
    print('COMPLETED', args.output, flush=True)
if __name__ == '__main__':
    main()
