"""Figure 6 (v2 scalability) from results/revision/scalability.csv. Output: results/revision/figures/."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
R = Path(__file__).resolve().parents[2] / "results" / "revision"
d = pd.read_csv(R / "scalability.csv"); j = json.loads((R / "scalability.json").read_text())
o = R / "figures"; o.mkdir(exist_ok=True)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
ax[0].errorbar(d.n, d.t_total_s, yerr=d.t_total_sd, marker="o"); ax[0].set(xlabel="n records", ylabel="runtime (s)", title="(a) Generation+pool+validate")
ax[1].plot(d.n, d.peak_mb, marker="s", color="C1"); ax[1].axhline(d.baseline_mb.mean(), ls=":", color="gray")
ax[1].set(xlabel="n records", ylabel="peak working set (MB)", title="(b) Peak memory (dotted=baseline)")
ax[2].loglog(d.n, d.t_total_s, marker="o"); ax[2].set(xlabel="n (log)", ylabel="s (log)", title=f"(c) slope {j['loglog_slope']:.2f}, R$^2$ {j['loglog_r2']:.3f}")
fig.tight_layout(); fig.savefig(o / "figure6_scalability_v2.pdf"); fig.savefig(o / "figure6_scalability_v2.png", dpi=200)
