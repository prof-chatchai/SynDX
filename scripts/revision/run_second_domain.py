"""Second domain: ICHD-3 primary headache criteria (see headache_criteria.py).
Enumerates the discretised space, reports overlaps, samples a cohort and runs the same grouped-split classifier.
Writes results/strengthening/second_domain.json. Layer 1 style only (no Layer 2/3, no counterfactual tests)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from syndx.phase1_knowledge import headache_criteria as hc  # noqa: E402

cells = hc.all_cells()
ok = {dx: hc.check_cells(cells, dx) for dx in hc.DIAGNOSES}
named = [d for d in hc.DIAGNOSES if d != "other"]
k = np.sum([ok[d] for d in named], axis=0)
res = {"total_cells_per_label": len(cells), "total_cells": len(cells) * len(hc.DIAGNOSES),
       "admissible_cells_per_diagnosis": {d: int(ok[d].sum()) for d in hc.DIAGNOSES},
       "admissible_cells_total": int(sum(ok[d].sum() for d in hc.DIAGNOSES)),
       "vectors_admitting_a_named_diagnosis": int((k > 0).sum()),
       "vectors_admitting_exactly_one": int((k == 1).sum()), "vectors_admitting_two_or_more": int((k >= 2).sum()),
       "pairs_sharing_cells": {f"{a}|{b}": int((ok[a] & ok[b]).sum())
                               for i, a in enumerate(named) for b in named[i + 1:] if (ok[a] & ok[b]).any()},
       "simplifications": hc.SIMPLIFICATIONS}
rows = []
rng = np.random.default_rng(0)
F1S, per = [], {}
for seed in range(10):
    rng = np.random.default_rng(seed)
    parts = []
    for d in hc.DIAGNOSES:
        idx = np.flatnonzero(ok[d])
        take = rng.choice(idx, 1000, replace=len(idx) < 1000)  # equal class mix; small classes repeat cells
        parts.append(cells.iloc[take].assign(diagnosis=d))
    df = pd.concat(parts, ignore_index=True)
    X = pd.get_dummies(df.drop(columns="diagnosis").astype(str)).astype(float).to_numpy()
    y = df.diagnosis.map(hc.DIAGNOSES.index).to_numpy()
    groups = df.drop(columns="diagnosis").astype(str).agg("|".join, axis=1).to_numpy()
    tr, te = next(GroupShuffleSplit(1, test_size=.3, random_state=seed).split(X, y, groups))
    present = np.unique(y[tr])
    te = te[np.isin(y[te], present)]
    m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=.1, random_state=seed, n_jobs=4,
                      tree_method="hist").fit(X[tr], np.searchsorted(present, y[tr]))
    pred = present[m.predict(X[te])]
    f = f1_score(y[te], pred, average=None, labels=present)
    F1S.append(float(f.mean()))
    for l, v in zip(present, f):
        per.setdefault(hc.DIAGNOSES[l], []).append(float(v))
    rows.append({"seed": seed, "n": len(df), "distinct_cells": int(len(set(groups))), "macro_f1": F1S[-1]})
res["classifier"] = {"protocol": "1000 records per label drawn from admissible cells (with repeats where a label has <1000 cells), grouped split by cell",
                     "macro_f1_mean": float(np.mean(F1S)), "macro_f1_sd": float(np.std(F1S, ddof=1)),
                     "per_class_f1_mean": {k_: float(np.mean(v)) for k_, v in per.items()}, "per_seed": rows}
(ROOT / "results" / "strengthening" / "second_domain.json").write_text(json.dumps(res, indent=2))
print(json.dumps({k_: v for k_, v in res.items() if k_ != "simplifications"}, indent=1)[:3000])
