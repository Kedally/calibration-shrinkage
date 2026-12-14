"""Read-only audit of exact current prompt construction and right truncation."""
from project_config import ROOT, OFFLINE, ALPACA_PATH, PTB_PATH, WIKITEXT_REVISION, checkpoint_path
import os, json, random
from pathlib import Path
from transformers import AutoTokenizer
rows = json.loads((ALPACA_PATH).read_text(encoding='utf-8'))
tok = AutoTokenizer.from_pretrained('facebook/opt-125m', revision='27dcfa74d334bc871f3234de431e71c6eeba5dd6', local_files_only=OFFLINE, use_fast=True)
assert tok.is_fast and tok.truncation_side == 'right'

def build(r):
    p = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n' + r['instruction']
    if r['input']:
        p += '\n\n### Input:\n' + r['input']
    p += '\n\n### Response:\n'
    return (p, p + r['output'] + tok.eos_token)
stats = []
for start in range(0, len(rows), 256):
    rr = rows[start:start + 256]
    pairs = [build(r) for r in rr]
    enc = tok([f for p, f in pairs], return_offsets_mapping=True, truncation=False)
    for j, ((prefix, full), ids, offsets) in enumerate(zip(pairs, enc['input_ids'], enc['offset_mapping'])):
        cut = 512
        answer_start = len(prefix)
        answer_end = len(full) - len(tok.eos_token)
        ans = [k for k, (a, b) in enumerate(offsets) if k > 0 and b > answer_start and (a < answer_end) and (b > a)]
        kept = [k for k in ans if k < cut]
        prompt = [k for k, (a, b) in enumerate(offsets) if k > 0 and k < cut and (b <= answer_start) and (b > a)]
        eos_positions = [k for k, t in enumerate(ids) if k > 0 and t == tok.eos_token_id and (offsets[k][0] >= answer_end)]
        assert ids[-1] == tok.eos_token_id
        eos_kept = len(ids) <= cut
        if start == 0 and j < 3:
            actual = tok(full, truncation=True, max_length=cut)['input_ids']
            assert actual == ids[:cut]
        stats.append(dict(index=start + j, total_tokens=len(ids), answer_tokens=len(ans), retained_answer_tokens=len(kept), prompt_target_tokens=len(prompt), target_tokens=min(cut, len(ids)) - 1, truncated=len(ids) > cut, answer_truncated=len(kept) < len(ans), no_answer_targets=len(kept) == 0, empty_original_answer=len(ans) == 0, eos_retained=eos_kept, boundary_crossing=sum((a < answer_start < b for a, b in offsets))))
    if start % 5120 == 0:
        print('AUDIT', start, flush=True)

def aggregate(indices):
    ss = [stats[i] for i in indices]
    n = len(ss)
    out = {'samples': n}
    for key in ['truncated', 'answer_truncated', 'no_answer_targets', 'empty_original_answer', 'eos_retained']:
        count = sum((r[key] for r in ss))
        out[key] = {'count': count, 'percent': 100 * count / n}
    for key in ['answer_tokens', 'retained_answer_tokens', 'prompt_target_tokens', 'target_tokens', 'boundary_crossing']:
        out[key] = sum((r[key] for r in ss))
    out['prompt_share_of_loss_targets_percent'] = 100 * out['prompt_target_tokens'] / out['target_tokens']
    out['answer_retention_percent'] = 100 * out['retained_answer_tokens'] / out['answer_tokens']
    out['no_answer_example_indices'] = [r['index'] for r in ss if r['no_answer_targets']][:20]
    return out
report = {'tokenizer_revision': '27dcfa74d334bc871f3234de431e71c6eeba5dd6', 'max_length': 512, 'truncation_side': tok.truncation_side, 'mask_audit': {'labels_equals_input_ids': True, 'masked_prompt_tokens': 0, 'padding': 'none; microbatch1', 'causal_shift': 'first label excluded by causal LM; counts exclude index0', 'definition': 'response tokens identified by offset overlap with output text; boundary-crossing tokens counted as response', 'eos': 'final explicit EOS kept iff full sequence fits'}, 'groups': {'all': aggregate(range(len(rows)))}}
for n in [128, 512, 50000]:
    report['groups'][str(n)] = aggregate(random.Random(4242).sample(range(len(rows)), n))
out = ROOT / 'results/alpaca_token_audit.json'
out.write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
