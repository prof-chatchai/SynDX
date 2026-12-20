"""Generate Figure 6 (scalability analysis) from results/scalability_benchmark.csv.

Replaces the earlier fabricated figure6_scalability.pdf. Uses ONLY real
measurements produced by scripts/scalability_benchmark.py (seed 42):
N in {500, 1000, 2000, 5000, 10000}, wall-clock runtime, and peak RSS memory.
There is no per-layer timing breakdown in results/, so this figure reports
four real-data panels instead of fabricating a layer-wise breakdown:
  (a) total runtime vs N (linear axes)
  (b) peak memory vs N (linear axes)
  (c) runtime per patient vs N (linear axes)
  (d) log-log fit of runtime vs N, annotated with the OLS slope/R^2
      from results/scalability_fit.txt.

Output: figure6_scalability.pdf + .png written directly into LaTeX/DMKD/.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from pubviz import PALETTE, apply_pub_style  # noqa: E402

RESULTS_CSV = REPO_ROOT / "results" / "scalability_benchmark.csv"
FIT_TXT = REPO_ROOT / "results" / "scalability_fit.txt"
OUT_DIR = Path(r"D:/PhD-NU/LaTeX/DMKD")
OUT_STEM = "figure6_scalability"


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load_fit(path: Path) -> tuple[float, float]:
    text = path.read_text(encoding="utf-8")
    slope = float(re.search(r"slope.*?:\s*([\-\d.]+)", text).group(1))
    r2 = float(re.search(r"R\^2.*?:\s*([\-\d.]+)", text).group(1))
    return slope, r2


def main() -> None:
    rows = load_csv(RESULTS_CSV)
    n = np.array([int(r["n_patients"]) for r in rows], dtype=float)
    t = np.array([float(r["runtime_seconds"]) for r in rows], dtype=float)
    mem = np.array([float(r["peak_memory_mb"]) for r in rows], dtype=float)
    slope, r2 = load_fit(FIT_TXT)

    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.2))
    blue, orange = PALETTE[0], PALETTE[1]

    # (a) total runtime vs N
    ax = axes[0, 0]
    ax.plot(n, t, "o-", color=blue)
    ax.set_xlabel("Cohort size $N$ (patients)")
    ax.set_ylabel("Runtime (s)")
    ax.set_title("(a) Total generation runtime")

    # (b) peak memory vs N
    ax = axes[0, 1]
    ax.plot(n, mem, "s-", color=orange)
    ax.set_xlabel("Cohort size $N$ (patients)")
    ax.set_ylabel("Peak memory (MB)")
    ax.set_title("(b) Peak memory consumption")

    # (c) runtime per patient vs N
    ax = axes[1, 0]
    ax.plot(n, t / n, "^-", color=PALETTE[2])
    ax.set_xlabel("Cohort size $N$ (patients)")
    ax.set_ylabel("Runtime per patient (s)")
    ax.set_title("(c) Per-patient runtime")

    # (d) log-log fit
    ax = axes[1, 1]
    logn, logt = np.log10(n), np.log10(t)
    ax.plot(logn, logt, "o", color=blue, label="measured")
    fit_line = slope * logn + (logt.mean() - slope * logn.mean())
    # exact intercept from the same OLS as scalability_fit.txt
    intercept = np.polyfit(logn, logt, 1)[1]
    fit_line = slope * logn + intercept
    ax.plot(logn, fit_line, "--", color=orange, label=f"fit: slope={slope:.2f}, $R^2$={r2:.2f}")
    ax.set_xlabel(r"$\log_{10} N$")
    ax.set_ylabel(r"$\log_{10}$ runtime (s)")
    ax.set_title("(d) Log-log complexity fit")
    ax.legend(loc="upper left")

    fig.suptitle("")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{OUT_STEM}.{ext}", bbox_inches="tight", facecolor="white", dpi=300)
    plt.close(fig)
    print(f"saved {OUT_STEM}.pdf/.png -> {OUT_DIR}")


if __name__ == "__main__":
    main()
