"""Export matched A/B results without rounding before the log ratio."""
import csv
import json
import math
from pathlib import Path

folder = Path(__file__).resolve().parent / "results"

def read(name):
    data = json.loads((folder / name).read_text(encoding="utf-8"))
    assert data["status"] == "completed", name
    return data

wiki = read("recovery_stage_analysis.json")
ptb = read("ptb_stages_20261125_002327.json")
dense = {"WikiText-2": read("final_weight_verification_latency.json")["checks"]["dense"]["ppl"],
         "PTB": next(r["ppl"] for r in ptb["rows"] if r["stage"] == "dense")}
values = {}
for row in wiki["rows"]:
    for stage in ("before", "after_U", "after_V"):
        values["WikiText-2", row["seed"], stage, row["family"]] = row[stage + "_ppl"]
for row in ptb["rows"]:
    if row["stage"] != "dense":
        values["PTB", row["seed"], row["stage"], row["family"]] = row["ppl"]
assert len(values) == 36
with (folder / "paired_stage_ppl.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(["corpus", "calibration_seed", "stage", "dense_reference_ppl", "A_ppl", "B_ppl", "ln_B_over_A"])
    for corpus in dense:
        for seed in range(3):
            for stage in ("before", "after_U", "after_V"):
                a,b = [values[corpus, seed, stage, method] for method in ("ridge", "shrink")]
                assert all(math.isfinite(x) and x > 0 for x in [a,b])
                writer.writerow([corpus, seed, stage, dense[corpus], a, b, math.log(b/a)])
                print(corpus,seed,stage,round(a,3),round(b,3),round(math.log(b/a),5))
