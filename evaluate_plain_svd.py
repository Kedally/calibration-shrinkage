"""Evaluate unwhitened truncated SVD on the frozen two-corpus protocol."""
from project_config import ROOT, OFFLINE, ALPACA_PATH, PTB_PATH, WIKITEXT_REVISION, checkpoint_path
import json
import math
import os
import statistics
from pathlib import Path
RESULTS = Path(__file__).resolve().parent / 'results'
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

@torch.inference_mode()
def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    ref = json.loads((RESULTS / 'factorial_50k_seed0.json').read_bytes())
    ptb = json.loads((RESULTS / 'ptb_stages_20261125_002327.json').read_bytes())
    revision = ref['protocol']['model_revision']
    rank = ref['protocol']['rank']
    tokenizer = AutoTokenizer.from_pretrained('facebook/opt-125m', revision=revision, local_files_only=OFFLINE)
    model = AutoModelForCausalLM.from_pretrained('facebook/opt-125m', revision=revision, local_files_only=OFFLINE, torch_dtype=torch.float32, attn_implementation='eager').cuda().eval()
    raw = (PTB_PATH).read_bytes()
    dataset = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', revision=WIKITEXT_REVISION)
    texts = {'WikiText-2': '\n\n'.join(dataset['test']['text']), 'PTB': '\n'.join((line.strip() for line in raw.decode().splitlines()))}
    records = {}
    for corpus, text in texts.items():
        ids = tokenizer(text, return_tensors='pt').input_ids[0]
        start, stop = ref['protocol']['final_test_blocks'] if corpus == 'WikiText-2' else (0, len(ids) // 256)
        records[corpus] = ids[start * 256:stop * 256].reshape(-1, 256).cuda()
    rows = []
    for method in ['dense', 'plain_svd']:
        if method == 'plain_svd':
            for layer in model.model.decoder.layers:
                for name in ['q_proj', 'k_proj', 'v_proj', 'out_proj']:
                    linear = getattr(layer.self_attn, name)
                    u, s, vh = torch.linalg.svd(linear.weight, full_matrices=False)
                    right = torch.nn.Linear(768, rank, bias=False).cuda()
                    left = torch.nn.Linear(rank, 768).cuda()
                    right.weight.copy_(vh[:rank])
                    left.weight.copy_(u[:, :rank] * s[:rank])
                    left.bias.copy_(linear.bias)
                    setattr(layer.self_attn, name, torch.nn.Sequential(right, left))
        count = sum((p.numel() for p in model.parameters()))
        assert count == (ref['dense_params'] if method == 'dense' else ref['final'][0]['updated_parameters'])
        for corpus, blocks in records.items():
            losses = [model(x[None], labels=x[None], use_cache=False).loss.item() for x in blocks]
            assert all(map(math.isfinite, losses))
            if method == 'dense':
                expected = ref['dense_test'] if corpus == 'WikiText-2' else next((r for r in ptb['rows'] if r['family'] == 'dense'))
                assert len(expected['block_nll']) == len(losses)
                assert max((abs(a - b) for a, b in zip(losses, expected['block_nll']))) < 1e-05
            ppl = math.exp(statistics.mean(losses))
            rows.append(dict(method=method, corpus=corpus, parameters=count, block_nll=losses, ppl=ppl))
            print(method, corpus, ppl, flush=True)
    out = RESULTS / 'plain_svd_baseline.json'
    temp = out.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(status='completed', rank=rank, revision=revision, rows=rows), indent=2))
    temp.replace(out)
if __name__ == '__main__':
    main()
