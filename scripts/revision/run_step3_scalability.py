"""Step 3: scalability of the v2 pipeline (L1 v2 + L2 + L3 generation, pooling, validator filter).
Each (n, rep) runs in a fresh subprocess; memory = peak working set (psutil) of that process, includes
interpreter+imports baseline (reported separately as baseline_mb). Seed fixed = 42.
Excludes classifier evaluation. n = records requested per layer AND pooled cohort size.
"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "revision_noresample"
W = json.loads((OUT / "grid.json").read_text())["selected_weights"]
NS = [500, 1000, 2000, 5000, 10000]
REPS = 3
CHILD = r'''
import sys, time, json, psutil
sys.path.insert(0, r"%s")
import pipeline_v2 as P
pr = psutil.Process()
base = pr.memory_info().peak_wset/2**20
W = json.loads((P.RESULTS / "grid.json").read_text())["selected_weights"]
n = int(sys.argv[1]); s = 42
P.valid_cells()
t0 = time.perf_counter(); L = P.build_layers(n, s); t1 = time.perf_counter()
pooled = P.pool([L["L1"], L["L2"], L["L3"]], W, n, s); t2 = time.perf_counter()
final, rep = P.final_cohort(pooled); t3 = time.perf_counter()
print(json.dumps({"n": n, "t_generate_s": t1-t0, "t_pool_s": t2-t1, "t_validate_s": t3-t2,
  "t_total_s": t3-t0, "peak_mb": pr.memory_info().peak_wset/2**20, "baseline_mb": base, "n_final": len(final)}))
''' % str(HERE)
rows = []
for n in NS:
    for r in range(REPS):
        o = subprocess.run([sys.executable, "-c", CHILD, str(n)], capture_output=True, text=True)
        rows.append({**json.loads(o.stdout.strip().splitlines()[-1]), "rep": r}); print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT / "scalability_per_rep.csv", index=False)
a = df.groupby("n").agg(t_total_s=("t_total_s", "mean"), t_total_sd=("t_total_s", "std"),
    t_generate_s=("t_generate_s", "mean"), t_pool_s=("t_pool_s", "mean"), t_validate_s=("t_validate_s", "mean"),
    peak_mb=("peak_mb", "mean"), baseline_mb=("baseline_mb", "mean"), n_final=("n_final", "mean")).reset_index()
a.to_csv(OUT / "scalability.csv", index=False)
x, y = np.log(a.n), np.log(a.t_total_s); sl, ic = np.polyfit(x, y, 1)
r2 = 1 - ((y - (sl*x+ic))**2).sum() / ((y - y.mean())**2).sum()
(OUT / "scalability.json").write_text(json.dumps({"pipeline": "v2 (L1 v2 + L2 + L3 + pool + validator)", "weights": W,
  "reps": REPS, "loglog_slope": sl, "loglog_r2": r2, "rows": a.to_dict("records"),
  "caveat": "peak_mb is process peak working set incl. ~baseline_mb interpreter/imports; single machine; evaluation excluded."}, indent=2, default=float))
print(a.round(3)); print(sl, r2)
