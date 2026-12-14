"""Frozen 90%-parameter attention compression comparison; select on validation only."""
from project_config import ROOT, OFFLINE, ALPACA_PATH, PTB_PATH, WIKITEXT_REVISION, checkpoint_path
import argparse
import os
from pathlib import Path
parser = argparse.ArgumentParser(description='OPT-125M covariance regularization experiment')
parser.add_argument('--output', type=Path, default=Path('results/followup.json'))
parser.add_argument('--calibration-seed', type=int, default=0)
parser.add_argument('--training-seed', type=int, default=0)
parser.add_argument('--training-samples', type=int, default=128)
parser.add_argument('--training-epochs', type=int, default=1)
parser.add_argument('--prepare-only', action='store_true', help='Load/download assets without GPU experiments')
parser.add_argument('--cal4-low-damping', action='store_true', help='Use four calibration blocks and compare both lambdas at epsilon=1e-4')
parser.epilog = "Shared options: --cache-dir DIR --dataset-cache DIR --data-dir DIR --alpaca-path FILE --ptb-path FILE --offline (default: online, or HF_HUB_OFFLINE)."
args = parser.parse_args()
import torch, json, time, random, copy, math
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
CALIBRATION_BLOCKS = 4 if args.cal4_low_damping else 16
GRID = [('ridge', 0, 0.0001), ('shrink', 0.3, 0.0001 if args.cal4_low_damping else 0.3)]

@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained('facebook/opt-125m', revision='27dcfa74d334bc871f3234de431e71c6eeba5dd6', local_files_only=OFFLINE, torch_dtype=torch.float32, attn_implementation='eager').eval()
    tok = AutoTokenizer.from_pretrained('facebook/opt-125m', revision=model.config._commit_hash, local_files_only=OFFLINE)
    ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', revision=WIKITEXT_REVISION)
    if args.prepare_only:
        print('Model, tokenizer and dataset loaded successfully.')
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for the frozen experiment')
    manifest = args.output.with_suffix('.resume_manifest.json')
    config = {'args': {k: str(v) for k, v in vars(args).items()}, 'grid': GRID, 'protocol_version': 1}
    if not args.cal4_low_damping:
        config['args'].pop('cal4_low_damping')
    config = json.loads(json.dumps(config))
    if manifest.exists():
        assert json.loads(manifest.read_text()) == config, 'Resume configuration mismatch'
        if args.output.exists() and json.loads(args.output.read_text())['status'] == 'completed':
            print('ALREADY COMPLETED', args.output, flush=True)
            return
    else:
        assert not args.output.exists(), 'Existing output has no matching resume manifest'
        args.output.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(config, indent=2), encoding='utf-8')
    model = model.cuda()
    ids = {s: tok('\n\n'.join(ds[s]['text']), return_tensors='pt').input_ids[0] for s in ['train', 'validation', 'test']}
    val = [ids['validation'][i * 256:(i + 1) * 256][None].cuda() for i in range(80, 144)]
    test = [ids['test'][i * 256:(i + 1) * 256][None].cuda() for i in range(128, 256)]
    assert len(ids['test']) >= 256 * 256
    names = ['q_proj', 'k_proj', 'v_proj', 'out_proj']
    owners = [(block.self_attn, name) for block in model.model.decoder.layers for name in names]
    orig = [getattr(owner, name) for owner, name in owners]
    total = sum((p.numel() for p in model.parameters()))
    fixed = total - 48 * 768 * 768
    rank = math.floor((0.9 * total - fixed) / (48 * 1536))

    def restore():
        for (owner, name), m in zip(owners, orig):
            setattr(owner, name, m)

    def install(factors):
        for (owner, name), m, (left, right) in zip(owners, orig, factors):
            a = torch.nn.Linear(768, rank, bias=False).cuda()
            b = torch.nn.Linear(rank, 768).cuda()
            a.weight.copy_(right)
            b.weight.copy_(left)
            b.bias.copy_(m.bias)
            setattr(owner, name, torch.nn.Sequential(a, b).eval())

    def evaluate(blocks):
        torch.cuda.synchronize()
        t = time.perf_counter()
        losses = [model(x, labels=x, use_cache=False).loss.item() for x in blocks]
        torch.cuda.synchronize()
        return dict(nll=sum(losses) / len(losses), block_nll=losses, seconds=time.perf_counter() - t, tokens=len(losses) * 255)
    report = {'status': 'running', 'protocol': {'grid': GRID, 'targets': 'all 48 q/k/v/out attention projections', 'rank': rank, 'seeds': [args.calibration_seed], 'training_seed': args.training_seed, 'alpaca_sampling_seed': 4242, 'calibration_sequences': CALIBRATION_BLOCKS, 'sequence_length': 256, 'selection_validation_blocks': [80, 144], 'final_test_blocks': [128, 256], 'selection_rule': 'Predefined grid; no retuning', 'model_revision': model.config._commit_hash, 'note': 'follow-up after prior test inspection; new held-out segment, same corpus/model; no sequential correction; not independent corpus confirmation'}, 'dense_params': total, 'dense_validation': evaluate(val), 'dense_test': evaluate(test), 'rows': [], 'final': []}
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        report['elapsed_seconds'] = time.perf_counter() - start
        report['peak_gpu_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
        temp = out.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2), encoding='utf-8')
        temp.replace(out)
    save()
    print('START rank', rank, 'ratio', (fixed + 48 * rank * 1536) / total, flush=True)
    for seed in [args.calibration_seed]:
        restore()
        indices = random.Random(seed).sample(range(len(ids['train']) // 256), CALIBRATION_BLOCKS)
        sums = [torch.zeros(768, device='cuda') for _ in orig]
        moments = [torch.zeros(768, 768, device='cuda') for _ in orig]
        counts = [0] * 48
        hooks = []

        def hook(j):

            def collect(m, a):
                x = a[0].detach().reshape(-1, 768)
                sums[j].add_(x.abs().sum(0))
                moments[j].add_(x.T @ x)
                counts[j] += len(x)
            return collect
        for j, m in enumerate(orig):
            hooks.append(m.register_forward_pre_hook(hook(j)))
        t = time.perf_counter()
        for ix in indices:
            model(ids['train'][ix * 256:(ix + 1) * 256][None].cuda(), use_cache=False)
        for h in hooks:
            h.remove()
        for j in range(48):
            sums[j] /= counts[j]
            moments[j] /= counts[j]
        torch.cuda.synchronize()
        stats_time = time.perf_counter() - t
        best = {}
        for family, param, damp in GRID:
            restore()
            t = time.perf_counter()
            factors = []
            for m, s, c in zip(orig, sums, moments):
                w = m.weight.detach()
                if family == 'asvd':
                    scale = s.pow(param) + 1e-06
                    u, d, v = torch.linalg.svd(w * scale, full_matrices=False)
                    left = u[:, :rank] * d[:rank]
                    right = v[:rank] / scale
                else:
                    lam = param if family == 'shrink' else 0
                    cc = (1 - lam) * c + lam * torch.diag(c.diag()) + damp * c.diag().mean() * torch.eye(768, device='cuda')
                    ll = torch.linalg.cholesky(cc)
                    u, d, v = torch.linalg.svd(w @ ll, full_matrices=False)
                    left = u[:, :rank] * d[:rank]
                    right = torch.linalg.solve_triangular(ll.T, v[:rank].T, upper=True).T
                factors.append((left.contiguous(), right.contiguous()))
            torch.cuda.synchronize()
            factor_time = time.perf_counter() - t
            install(factors)
            actual = sum((p.numel() for p in model.parameters()))
            assert actual == fixed + 48 * rank * 1536
            result = evaluate(val)
            row = dict(seed=seed, family=family, param=param, damping=damp, parameters=actual, parameter_ratio=actual / total, stats_seconds=stats_time, factor_seconds=factor_time, calibration_blocks=indices, validation=result)
            report['rows'].append(row)
            if family not in best or result['nll'] < best[family]['row']['validation']['nll']:
                best[family] = {'row': row, 'factors': [(l.cpu(), r.cpu()) for l, r in factors]}
            save()
            print(seed, family, param, damp, result['nll'], flush=True)
            del factors
        for family in ['ridge', 'shrink']:
            install(best[family]['factors'])
            final = dict(seed=seed, family=family, selected_param=best[family]['row']['param'], selected_damping=best[family]['row']['damping'], test=evaluate(test))
            from alpaca_lora_resumable import update
            data = json.loads(ALPACA_PATH.read_text(encoding='utf-8'))
            train_indices = random.Random(4242).sample(range(len(data)), args.training_samples)
            train_blocks = []
            for ix in train_indices:
                row = data[ix]
                prompt = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n' + row['instruction']
                if row['input']:
                    prompt += '\n\n### Input:\n' + row['input']
                prompt += '\n\n### Response:\n' + row['output'] + tok.eos_token
                batch = tok(prompt, return_tensors='pt', max_length=512, truncation=True)
                batch['labels'] = batch['input_ids'].clone()
                train_blocks.append(batch)
            final['update_protocol'] = {'data': 'yahma/alpaca-cleaned', 'sample_indices': train_indices, 'epochs_per_factor': args.training_epochs, 'lora_rank': 8, 'alpha': 16, 'lr': 0.0001, 'accumulation': 64, 'max_length': 512, 'loss': 'full prompt and response', 'order': ['U', 'V'], 'training_seed': args.training_seed, 'calibration_seed': seed, 'alpaca_sampling_seed': 4242, 'note': 'controlled calibration sensitivity; training randomness fixed; not full official recipe'}
            torch.cuda.synchronize()
            update_start = time.perf_counter()
            final['training'] = update(model, owners, train_blocks, args.training_seed, epochs=args.training_epochs, accumulation=64, checkpoint_prefix=args.output.with_name(args.output.stem + '_' + family + '_stage'))
            torch.cuda.synchronize()
            final['update_seconds'] = time.perf_counter() - update_start
            checkpoint = args.output.with_name(args.output.stem + '_' + family + '_seed' + str(seed) + '.pt')
            torch.save({'factors': [{'right': getattr(o, n)[0].state_dict(), 'left': getattr(o, n)[1].state_dict()} for o, n in owners], 'rank': rank, 'model_revision': model.config._commit_hash, 'protocol': final['update_protocol']}, checkpoint)
            final['checkpoint'] = str(checkpoint)
            final['updated_test'] = evaluate(test)
            final['updated_parameters'] = sum((p.numel() for p in model.parameters()))
            assert final['updated_parameters'] == fixed + 48 * rank * 1536
            report['final'].append(final)
            save()
            print('FINAL', seed, family, 'updated_PPL', math.exp(final['updated_test']['nll']), flush=True)
        del best, sums, moments
    restore()
    check = evaluate(val)
    assert abs(check['nll'] - report['dense_validation']['nll']) < 1e-06
    report['restored_validation'] = check
    report['status'] = 'completed'
    save()
if __name__ == '__main__':
    main()
