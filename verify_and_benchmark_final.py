from project_config import ROOT, OFFLINE, ALPACA_PATH, PTB_PATH, WIKITEXT_REVISION, checkpoint_path
import os, json, time, math, statistics
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    folder = ROOT / 'results'
    ref = json.loads((folder / 'alpaca_50k_seed0.json').read_text())
    assert ref['status'] == 'completed'
    out = folder / 'final_weight_verification_latency.json'
    if out.exists():
        raise FileExistsError(out)
    revision = ref['protocol']['model_revision']
    model = AutoModelForCausalLM.from_pretrained('facebook/opt-125m', revision=revision, local_files_only=OFFLINE, torch_dtype=torch.float32, attn_implementation='eager').cuda().eval()
    tok = AutoTokenizer.from_pretrained('facebook/opt-125m', revision=revision, local_files_only=OFFLINE)
    ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', revision=WIKITEXT_REVISION)
    ids = tok('\n\n'.join(ds['test']['text']), return_tensors='pt').input_ids[0]
    blocks = [ids[i * 256:(i + 1) * 256][None].cuda() for i in range(128, 256)]
    owners = [(b.self_attn, n) for b in model.model.decoder.layers for n in ['q_proj', 'k_proj', 'v_proj', 'out_proj']]
    variants = {'dense': [getattr(o, n) for o, n in owners]}
    report = {'status': 'running', 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'precision': 'float32', 'attention': 'eager', 'cpu_threads': 4, 'checks': {}, 'timing': [], 'protocol': {'rounds': 3, 'warmups': 2, 'samples_per_round': 7, 'batch_sizes': [1, 4], 'prompt_tokens': 128, 'decode_steps': 32, 'order': 'Latin rotation dense/ridge/shrink', 'pure_decode': 'prefill excluded; KV cache built fresh before each sample', 'generation': 'greedy fixed steps, no EOS early stop', 'timing': 'CUDA synchronized wall clock; excludes loading/tokenization'}}

    def save():
        out.write_text(json.dumps(report, indent=2), encoding='utf-8')

    def select(name):
        for (o, n), m in zip(owners, variants[name]):
            setattr(o, n, m)

    def eval_loss():
        return [model(x, labels=x, use_cache=False).loss.item() for x in blocks]
    dense_params = sum((p.numel() for p in model.parameters()))
    for name in ['dense', 'ridge', 'shrink']:
        if name != 'dense':
            r = next((r for r in ref['final'] if r['family'] == name))
            path = checkpoint_path(r['checkpoint'])
            ck = torch.load(path, map_location='cpu', weights_only=True)
            assert ck['model_revision'] == revision and len(ck['factors']) == 48
            mods = []
            for f in ck['factors']:
                a = torch.nn.Linear(768, ck['rank'], bias=False)
                b = torch.nn.Linear(ck['rank'], 768)
                a.load_state_dict(f['right'], strict=True)
                b.load_state_dict(f['left'], strict=True)
                assert all((torch.isfinite(v).all() for g in f.values() for v in g.values()))
                mods.append(torch.nn.Sequential(a, b).cuda().eval())
            variants[name] = mods
        select(name)
        losses = eval_loss()
        n = sum((p.numel() for p in model.parameters()))
        target = ref['dense_test'] if name == 'dense' else r['updated_test']
        error = max((abs(a - b) for a, b in zip(losses, target['block_nll'])))
        assert len(losses) == len(target['block_nll']) and error <= 1e-06
        assert n == (ref['dense_params'] if name == 'dense' else r['updated_parameters'])
        report['checks'][name] = {'parameters': n, 'parameter_ratio': n / dense_params, 'ppl': math.exp(statistics.mean(losses)), 'max_block_nll_difference': error, 'block_nll': losses}
        if name != 'dense':
            pass
        save()
        print('VERIFIED', name, report['checks'][name]['ppl'], n, flush=True)

    def prepare(x, mode):
        if mode == 'decode':
            o = model(x, use_cache=True)
            return (o, o.past_key_values)
        return None

    def invoke(x, mode, state):
        if mode == 'prefill':
            return model(x, use_cache=True)
        if mode == 'decode':
            o, past = state
        else:
            o = model(x, use_cache=True)
            past = o.past_key_values
        for _ in range(32):
            token = o.logits[:, -1:].argmax(-1)
            o = model(token, past_key_values=past, use_cache=True)
            past = o.past_key_values
        return o
    names = ['dense', 'ridge', 'shrink']
    for cycle in range(3):
        for name in names[cycle:] + names[:cycle]:
            select(name)
            for batch in [1, 4]:
                x = blocks[0][:, :128].repeat(batch, 1)
                for mode in ['prefill', 'decode', 'end_to_end']:
                    for _ in range(2):
                        invoke(x, mode, prepare(x, mode))
                    times = []
                    for _ in range(7):
                        state = prepare(x, mode)
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        output = invoke(x, mode, state)
                        torch.cuda.synchronize()
                        times.append((time.perf_counter() - t) * 1000)
                        del output, state
                    report['timing'].append({'round': cycle, 'variant': name, 'batch': batch, 'mode': mode, 'samples_ms': times, 'median_ms': statistics.median(times)})
            save()
            print('TIMED', cycle, name, flush=True)
    report['status'] = 'completed'
    save()
if __name__ == '__main__':
    main()
