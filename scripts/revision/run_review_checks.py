"""Checks on the no-resampling cohort: distinct records within and across layers,
per-class F1 over ten seeds, source mix per class and train/test copies.
Writes results/revision_noresample/review_checks.json."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_v2 as P

COLS = P.CANON_COLS
W = json.loads((P.RESULTS / "grid.json").read_text())["selected_weights"]
rows, pc, src, t_dist = [], [], [], None


def keys(df, cols=COLS):
    return df[cols].astype(str).agg("|".join, axis=1)


for s in range(10):
    L = P.build_layers(10000, s)
    pooled = P.pool([L["L1"], L["L2"], L["L3"]], W, 10000, s)
    final, _ = P.final_cohort(pooled)
    key = keys(final)
    ev = P.evaluate(final, s, grouped=True, return_model=True)
    d, te = ev["_frame"], ev["_test_index"]
    r = {"seed": s, "l3_retained_available": len(L["L3"]), "n_pooled": len(pooled),
         "n_final": len(final), "n_distinct": int(key.nunique()), "f1_grouped": ev["macro_f1"],
         "l3_unknown_fraction": L["meta"]["l3_unknown_fraction"]}
    for k in ("L1", "L2", "L3"):
        r[f"{k}_exact_duplicates"] = int(len(L[k]) - keys(L[k]).nunique())
    allk = [set(keys(L[k])) for k in ("L1", "L2", "L3")]
    r["cross_layer_duplicates"] = len(allk[0] & allk[1]) + len(allk[0] & allk[2]) + len(allk[1] & allk[2])
    # distinct vectors as the classifier sees them (21 features + diagnosis)
    fk = pd.Series([dx + "|" + "|".join(map(str, row)) for dx, row in zip(final["diagnosis"], P.featurize(final))])
    r["n_distinct_feature_vectors"] = int(fk.nunique())
    for name, grouped in (("grouped", True), ("random", False)):
        tr_i, te_i = P.split(final, s, grouped)
        r[f"test_copy_in_train_{name}"] = float(key.iloc[te_i].isin(set(key.iloc[tr_i])).mean())
        r[f"test_featurecopy_in_train_{name}"] = float(fk.iloc[te_i].isin(set(fk.iloc[tr_i])).mean())
    sig = P.group_keys(final)
    tr_i, te_i = P.split(final, s, True)
    r.update({"n_signatures": len(set(sig)), "train_signatures": len(set(sig[tr_i])),
              "test_signatures": len(set(sig[te_i])), "n_train": len(tr_i), "n_test": len(te_i),
              "n_classes_test": int(final["diagnosis"].iloc[te_i].nunique())})
    pc.append({k: v["f1"] for k, v in ev["per_class"].items()})
    src.append(pd.crosstab(final["diagnosis"], final["layer"]))
    if s == 0:
        t_dist = d.iloc[te]["diagnosis"].value_counts().to_dict()
    rows.append(r)
    print(r, flush=True)
df = pd.DataFrame(rows)
share = sum(x.reindex(columns=["L1", "L2", "L3"], fill_value=0) for x in src) / 10
out = {"weights": W, "summary": {c: P.ci95(df[c]) for c in df.columns if c != "seed"},
       "per_class_f1_mean": pd.DataFrame(pc).mean().to_dict(),
       "mean_records_per_class_by_layer": share.to_dict("index"),
       "seed0_test_records_per_class": t_dist, "per_seed": rows}
(P.RESULTS / "review_checks.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps({k: v for k, v in out.items() if k != "per_seed"}, indent=1, default=float))
