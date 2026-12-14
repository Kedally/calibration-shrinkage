"""Summarize paired effects. Negative differences favor shrinkage."""
import json
import math
import statistics
from pathlib import Path

folder = Path(__file__).resolve().parent / "results"
data = json.loads((folder / "estimation_error.json").read_bytes())
rows = data["rows"]
ref = set(data["reference_indices"])
assert len(ref) == 512 and all(ref.isdisjoint(c["indices"]) for c in data["calibration"])
pairs = []
for base in rows:
    if base["lam"] != 0:
        continue
    b, s, e = (base[k] for k in ("budget","seed","eps"))
    alt, = (r for r in rows if (r["budget"],r["seed"],r["eps"],r["lam"]) == (b,s,e,0.3))
    pairs.append(dict(budget=b,seed=s,eps=e,off_change=alt["mean_off"]-base["mean_off"],
        reconstruction_change=alt["mean_reconstruction"]-base["mean_reconstruction"],
        log_ppl_change=alt["validation_nll"]-base["validation_nll"]))
assert len(pairs)==18
for b in (4,16,64):
    for e in (0.0001,0.3):
        group=[p for p in pairs if (p["budget"],p["eps"])==(b,e)]
        print(b,e,[(round(statistics.mean(p[k] for p in group),5),sum(p[k]<0 for p in group))
                  for k in ("off_change","reconstruction_change","log_ppl_change")])
for e in (0.0001,0.3):
    group=[p for p in pairs if p["eps"]==e]
    for k in ("off_change","reconstruction_change"):
        print(e,k,'Pearson r',round(statistics.correlation([p[k] for p in group],[p["log_ppl_change"] for p in group]),3))
(folder/"estimation_error_pairs.json").write_text(json.dumps(pairs,indent=2))
