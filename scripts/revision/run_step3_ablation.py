"""Step 3: four-cohort ablation on the v2 pipeline (replaces missing ablation_four_cohorts.csv).
Cohorts (weights over L1/L2/L3; L2 weight in the SELECTED config is 0 by grid.json):
  C1 L1_only        [1,0,0]
  C2 L1+L2          [.5,.5,0]   (only config in which Bayesian layer contributes)
  C3 L1+L3 (full)   selected weights from grid.json (0.3/0/0.7)
  C4 L1+L2+L3 equal [1,1,1]
Seeds 0-9 (same as run_revision_experiments), grouped split, validator filter.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_v2 as P
OUT = P.RESULTS
N = 10000
g = json.loads((OUT / "grid.json").read_text())
w_sel = g["selected_weights"]
COH = {"C1_L1_only": [1, 0, 0], "C2_L1+L2": [.5, .5, 0],
       "C3_L1+L3_full_selected": w_sel, "C4_L1+L2+L3_equal": [1, 1, 1]}
ref = P.build_layer1_v2(N, 999, "diversity")
rows = []
for s in range(10):
    L = P.build_layers(N, s)
    for name, w in COH.items():
        pooled = P.pool([L["L1"], L["L2"], L["L3"]], w, N, s)
        final, rep = P.final_cohort(pooled)
        ev = P.evaluate(final, s, grouped=True)
        rows.append({"seed": s, "cohort": name, "w1": w[0], "w2": w[1], "w3": w[2],
                     "macro_f1": ev["macro_f1"], "roc_auc_macro_ovr": ev.get("roc_auc_macro_ovr"),
                     "balanced_accuracy": ev["balanced_accuracy"],
                     "conformance_pre_filter": rep["admissible_rate"], "n_final": len(final),
                     **P.fidelity(ref, final), **P.coverage(final)})
df = pd.DataFrame(rows)
df.to_csv(OUT / "ablation_four_cohorts_per_seed.csv", index=False)
num = df.drop(columns=["seed"]).groupby("cohort").agg(["mean", "std"])
agg = df.drop(columns=["seed"]).groupby("cohort").mean(numeric_only=True)
agg.insert(0, "n_seeds", 10)
sd = df.groupby("cohort")[["macro_f1", "mean_kl", "mean_js", "conformance_pre_filter"]].std().add_suffix("_sd")
out = agg.join(sd).reset_index()
out.to_csv(OUT / "ablation_four_cohorts.csv", index=False)
(OUT / "ablation_four_cohorts.json").write_text(json.dumps({
    "note": "v2 pipeline, 10 seeds, grouped split. L2 weight in selected config = 0, so C3 is an L1+L3 pool; Bayesian layer only contributes in C2/C4. Pooling = proportional mixture, not learned fusion.",
    "selected_weights": w_sel, "summary": out.to_dict("records")}, indent=2, default=float))
print(out.round(4).T)
