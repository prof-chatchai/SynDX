"""Post-hoc checks added after internal review (2026-12-21).
Sampling with replacement in Layer 3, per-class F1 over ten seeds, source mix per class,
and a sensitivity run in which Layer 3 is large enough that no record is reused.
Writes results/revision/review_checks.json. Nothing else is overwritten."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_v2 as P

COLS = P.CANON_COLS
W = json.loads((P.RESULTS / "grid.json").read_text())["selected_weights"]
rows, pc, pc_nr, src, t_dist = [], [], [], [], None
for s in range(10):
    L = P.build_layers(10000, s)
    final, _ = P.final_cohort(P.pool([L["L1"], L["L2"], L["L3"]], W, 10000, s))
    key = final[COLS].astype(str).agg("|".join, axis=1)
    f3 = final["layer"] == "L3"
    ev = P.evaluate(final, s, grouped=True, return_model=True)
    d, te = ev["_frame"], ev["_test_index"]
    r = {"seed": s, "l3_retained_available": len(L["L3"]), "l3_quota": int(round(W[2] * 10000)),
         "n_final": len(final), "n_distinct": int(key.nunique()),
         "n_l3_final": int(f3.sum()), "n_l3_distinct": int(key[f3].nunique()),
         "f1_grouped": ev["macro_f1"]}
    for name, grouped in (("grouped", True), ("random", False)):
        tr_i, te_i = P.split(final, s, grouped)
        r[f"test_copy_in_train_{name}"] = float(key.iloc[te_i].isin(set(key.iloc[tr_i])).mean())
    pc.append({k: v["f1"] for k, v in ev["per_class"].items()})
    src.append(pd.crosstab(final["diagnosis"], final["layer"]))
    if s == 0:
        test = d.iloc[te]
        tk = test[COLS].astype(str).agg("|".join, axis=1)
        t_dist = {dx: int(tk[test["diagnosis"] == dx].nunique()) for dx in test["diagnosis"].unique()}
    # no-reuse sensitivity: draw a larger Layer 3 so the quota is met without replacement
    l3, _, _ = P.build_layer3(20000, s)
    pooled = P.pool([L["L1"], L["L2"], l3], W, 10000, s)
    fin, rep = P.final_cohort(pooled)
    e2 = P.evaluate(fin, s, grouped=True)
    r.update({"noreuse_l3_available": len(l3), "noreuse_n_final": len(fin), "noreuse_conformance": rep["admissible_rate"],
              "noreuse_f1_grouped": e2["macro_f1"], "noreuse_f1_random": P.evaluate(fin, s, grouped=False)["macro_f1"],
              "noreuse_n_classes": P.coverage(fin)["n_classes_present"]})
    pc_nr.append({k: v["f1"] for k, v in e2["per_class"].items()})
    rows.append(r)
    print(r, flush=True)
df = pd.DataFrame(rows)
share = sum(src) / 10
out = {"summary": {c: P.ci95(df[c]) for c in df.columns if c != "seed"},
       "per_class_f1_mean": pd.DataFrame(pc).mean().to_dict(),
       "per_class_f1_mean_noreuse": pd.DataFrame(pc_nr).mean().to_dict(),
       "mean_records_per_class_by_layer": share.to_dict("index"),
       "seed0_distinct_test_records_per_class": t_dist, "per_seed": rows}
(P.RESULTS / "review_checks.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps({k: v for k, v in out.items() if k != "per_seed"}, indent=1, default=float))
