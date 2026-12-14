"""CPU-only audit of completed runs, damping, and saved recovery factors."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import json
import statistics
from pathlib import Path
import torch
torch.set_num_threads(1)
folder = Path(__file__).resolve().parent
results = folder / 'results'
names = ['alpaca_50k_seed0.json', 'alpaca_50k_seed1.json', 'alpaca_50k_seed2_retry_20261121_135148.json']
names += [f'factorial_50k_seed{i}.json' for i in range(3)]
audit, factors = ([], [])
baseline = None
keys = ['sample_indices', 'epochs_per_factor', 'lora_rank', 'alpha', 'lr', 'accumulation', 'max_length', 'loss', 'order']
for name in names:
    report = json.loads((results / name).read_bytes())
    assert report['status'] == 'completed'
    for run in report['final']:
        protocol = run['update_protocol']
        common = {key: protocol[key] for key in keys}
        if baseline is None:
            baseline = common
        assert common == baseline
        assert len(set(protocol['sample_indices'])) == 50000
        assert [s['stage'] for s in run['training']] == ['U', 'V']
        assert all((s['steps'] == 1564 and len(s['train_losses']) == 100000 for s in run['training']))
        paths = [results / f"{Path(name).stem}_{run['family']}_stage_{stage}.pt" for stage in ('U', 'V')]
        checkpoints = [torch.load(path, map_location='cpu', weights_only=True) for path in paths]
        assert all((len(c['factors']) == 48 for c in checkpoints))
        audit.append(dict(source=name, family=run['family'], stage_steps=[1564, 1564], recorded_training_seed=protocol.get('training_seed'), inferred_training_seed=0, inference_basis='seed0 pilot passes calibration seed=0; controlled runs record training seed=0'))
        for i, (u_stage, v_stage) in enumerate(zip(checkpoints[0]['factors'], checkpoints[1]['factors'])):
            left_u, right_u = (u_stage['1.weight'], u_stage['0.weight'])
            left_v, right_v = (v_stage['1.weight'], v_stage['0.weight'])
            assert torch.equal(left_u, left_v)
            assert torch.equal(u_stage['1.bias'], v_stage['1.bias'])
            wu = left_u @ right_u
            wv = left_v @ right_v
            factors.append(dict(source=name, seed=run['seed'], lam=run['selected_param'], eps=run['selected_damping'], layer=i // 4, projection=('q', 'k', 'v', 'out')[i % 4], left_norm_U=left_u.norm().item(), right_norm_U=right_u.norm().item(), left_norm_V=left_v.norm().item(), right_norm_V=right_v.norm().item(), factor_ratio_U=(left_u.norm() / right_u.norm()).item(), factor_ratio_V=(left_v.norm() / right_v.norm()).item(), relative_right_update=((right_v - right_u).norm() / right_u.norm()).item(), relative_weight_update_V=((wv - wu).norm() / wu.norm()).item()))
        print('Audited', name, run['family'], flush=True)
damping = json.loads((results / 'damping_scale.json').read_bytes())['rows']
assert len(damping) == 864
summary = []
for budget in (4, 16, 64):
    for lam, eps in ((0, 0.3), (0.3, 0.0001), (0, 0.0001), (0.3, 0.3)):
        group = [r for r in damping if (r['budget'], r['lam'], r['eps']) == (budget, lam, eps)]
        summary.append(dict(budget=budget, lam=lam, eps=eps, median_condition=statistics.median((r['condition_number'] for r in group)), median_shift_ratio=statistics.median((r['shift_over_median'] for r in group)), mean_dominated_fraction=statistics.mean((r['fraction_shift_exceeds_channel'] for r in group))))
output = dict(audit=audit, factors=factors, damping_summary=summary, limits='Factor norms depend on factorization scaling; only U-to-V updates measured. Initial-to-U needs initial factors.')
(results / 'cpu_diagnostics.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
for r in summary:
    if r['budget'] == 16:
        print(r)
for lam, eps in ((0, 0.3), (0.3, 0.0001), (0, 0.0001), (0.3, 0.3)):
    g = [r for r in factors if (r['lam'], r['eps']) == (lam, eps)]
    print('FACTOR', lam, eps, *(round(statistics.median((r[k] for r in g)), 4) for k in ('factor_ratio_U', 'factor_ratio_V', 'relative_weight_update_V')))
