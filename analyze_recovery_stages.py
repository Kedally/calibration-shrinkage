"""Evaluate saved U-stage checkpoints; no training or parameter selection."""
from project_config import ROOT, OFFLINE, ALPACA_PATH, PTB_PATH, WIKITEXT_REVISION, checkpoint_path
import argparse
import os, json, math, statistics, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    folder = ROOT / 'results'
    out = folder / 'recovery_stage_analysis.json'
    parser = argparse.ArgumentParser()
    parser.add_argument('--factorial', action='store_true')
    factorial = parser.parse_args().factorial
    if factorial:
        out = folder / 'factorial_recovery_stage_analysis.json'
    if out.exists():
        raise FileExistsError(out)
    names = ['alpaca_50k_seed0.json', 'alpaca_50k_seed1.json', 'alpaca_50k_seed2_retry_20261121_135148.json']
    if factorial:
        names = [f'factorial_50k_seed{i}.json' for i in range(3)]
    refs = [json.loads((folder / n).read_text()) for n in names]
    assert all((r['status'] == 'completed' for r in refs))
    rev = refs[0]['protocol']['model_revision']
    model = AutoModelForCausalLM.from_pretrained('facebook/opt-125m', revision=rev, local_files_only=OFFLINE, torch_dtype=torch.float32, attn_implementation='eager').cuda().eval()
    tok = AutoTokenizer.from_pretrained('facebook/opt-125m', revision=rev, local_files_only=OFFLINE)
    ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', revision=WIKITEXT_REVISION)
    ids = tok('\n\n'.join(ds['test']['text']), return_tensors='pt').input_ids[0]
    blocks = [ids[i * 256:(i + 1) * 256][None].cuda() for i in range(128, 256)]
    owners = [(b.self_attn, n) for b in model.model.decoder.layers for n in ['q_proj', 'k_proj', 'v_proj', 'out_proj']]
    result = {'status': 'running', 'protocol': {'purpose': 'Locate reversal across recovery stages; exploratory, not causal proof', 'test_blocks': [128, 256], 'sequence_length': 256, 'precision': 'FP32', 'model_revision': rev, 'sources': names}, 'rows': []}

    def save():
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(result, indent=2), encoding='utf-8')
        tmp.replace(out)
    for seed, (name, ref) in enumerate(zip(names, refs)):
        assert ref['protocol']['model_revision'] == rev
        for r in ref['final']:
            path = folder / (Path(name).stem + '_' + r['family'] + '_stage_U.pt')
            ck = torch.load(path, map_location='cpu', weights_only=True)
            assert ck['stage'] == 'U' and len(ck['factors']) == 48
            assert len(ck['history']) == 1 and len(ck['history'][0]['train_losses']) == 100000
            for (o, n), state in zip(owners, ck['factors']):
                rank = state['0.weight'].shape[0]
                pair = torch.nn.Sequential(torch.nn.Linear(768, rank, bias=False), torch.nn.Linear(rank, 768))
                pair.load_state_dict(state, strict=True)
                assert all((torch.isfinite(v).all() for v in state.values()))
                setattr(o, n, pair.cuda().eval())
            count = sum((p.numel() for p in model.parameters()))
            assert count == r['updated_parameters']
            losses = [model(x, labels=x, use_cache=False).loss.item() for x in blocks]
            assert all((math.isfinite(x) for x in losses))
            row = {'seed': seed, 'family': {'ridge': 'C', 'shrink': 'D'}[r['family']] if factorial else r['family'], 'parameters': count, 'checkpoint': str(path.relative_to(ROOT)), 'before_ppl': math.exp(statistics.mean(r['test']['block_nll'])), 'after_U_ppl': math.exp(statistics.mean(losses)), 'after_V_ppl': math.exp(statistics.mean(r['updated_test']['block_nll'])), 'after_U_block_nll': losses}
            result['rows'].append(row)
            save()
            print(seed, r['family'], {k: round(v, 5) for k, v in row.items() if k.endswith('ppl')}, flush=True)
    result['status'] = 'completed'
    save()
if __name__ == '__main__':
    main()
