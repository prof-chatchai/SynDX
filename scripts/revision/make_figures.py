"""Figures for the revised manuscript, drawn only from results/revision/*.json|csv.

Usage: python scripts/revision/make_figures.py <output_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "revision_noresample"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else RES / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "pdf.fonttype": 42, "font.size": 8, "axes.titlesize": 9,
                     "axes.labelsize": 8, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300})
C = {"blue": "#2b6cb0", "orange": "#dd6b20", "green": "#2f855a", "grey": "#718096",
     "red": "#c53030", "purple": "#6b46c1"}
DXLAB = {"stroke": "Stroke", "tia": "TIA", "ms": "MS", "bppv_pc": "BPPV (PC)",
         "vestibular_neuritis": "Vest. neuritis", "labyrinthitis": "Labyrinthitis",
         "menieres": "Menière's", "vestibular_migraine": "Vest. migraine", "pppd": "PPPD",
         "orthostatic_hod": "HOD", "cardiovascular": "Cardiovascular",
         "medication_induced": "Medication", "cervicogenic": "Cervicogenic", "other": "Other"}


def j(name):
    return json.loads((RES / f"{name}.json").read_text())


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


# Fig 1: architecture -------------------------------------------------------
def fig_architecture():
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=fc, ec="#2d3748", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=0.8, color="#2d3748"))

    box(1, 34, 21, 13, "Diagnostic criteria\n(B\u00e1r\u00e1ny, HINTS,\nTiTrATE) and\nrules of our own", "#edf2f7")
    box(1, 15, 21, 13, "Constraint set\n17 rules, each with\nsource and\nsource type", "#e2e8f0")
    arrow(11.5, 33.5, 11.5, 28.5)
    box(28, 36, 22, 11, "Layer 1\nSampler over the\nenumerated cells", "#bee3f8")
    box(28, 21, 22, 11, "Layer 2\nProbabilistic sampler\n(selected weight 0.1)", "#c6f6d5")
    box(28, 6, 22, 11, "Layer 3\nRule-based system\n(12 named rules)", "#fefcbf")
    for y in (41.5, 26.5, 11.5):
        arrow(22.5, 22.5, 27.5, y)
    box(55, 21, 20, 11, "Weighted pooling\n(weights from a\nmulti-objective grid)", "#fed7e2")
    for y in (41.5, 26.5, 11.5):
        arrow(50.5, y, 54.5, 26.5)
    box(80, 20, 19, 13, "Validator filter\n(same\nconstraint set);\nfinal cohort", "#e9d8fd")
    arrow(75.5, 26.5, 79.5, 26.5)
    box(80, 4, 19, 11, "Pre-specified\ncounterfactual\nconformance tests", "#feebc8")
    arrow(89.5, 20.5, 89.5, 15.5)
    save(fig, "fig1_architecture")


# Fig 2: enumeration -----------------------------------------------------------
def fig_enumeration():
    e = j("enumeration_v2")
    per = pd.Series(e["valid_cells_per_diagnosis"]).sort_values()
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.barh([DXLAB[k] for k in per.index], per.values, color=C["blue"])
    ax.set_xscale("log")
    ax.set_xlabel("Admissible cells (log scale)")
    for i, v in enumerate(per.values):
        ax.text(v * 1.08, i, f"{v:,}", va="center", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig2_enumeration")


# Fig 3: conformance --------------------------------------------------------
def fig_conformance():
    a = j("ablation")
    fus = a["fusion"]
    names = ["L1_only", "L2_only", "L3_only", "equal_pooling", "selected_pooling"]
    labels = ["Layer 1", "Layer 2", "Layer 3", "Equal pool", "Selected pool"]
    m = [fus[n]["conformance_pre_filter"]["mean"] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    bars = ax.bar(labels, m, color=[C["blue"], C["green"], C["orange"], C["grey"], C["purple"]])
    for b, v in zip(bars, m):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=7.5)
    ax.set_ylabel("Records admissible before filtering (%)")
    ax.set_ylim(0, 110)
    fig.tight_layout()
    save(fig, "fig3_conformance")


# Fig 4: multi-objective grid -------------------------------------------------
def fig_grid():
    g = pd.read_csv(RES / "grid_multiobjective.csv")
    sel = j("grid")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    sc = ax[0].scatter(g["mean_js"], g["macro_f1"], c=g["conformance_pre_filter"], cmap="viridis",
                       s=14, edgecolor="none")
    p = g[g["pareto"]]
    ax[0].scatter(p["mean_js"], p["macro_f1"], facecolor="none", edgecolor="k", s=26, lw=0.6, label="Pareto set")
    for row, mk, lab in ((sel["selected_row"], "*", "Selected (maximin)"), (sel["f1_only_row"], "X", "Macro-F1 only")):
        ax[0].scatter(row["mean_js"], row["macro_f1"], marker=mk, s=90, color=C["red"], edgecolor="k", lw=0.5, label=lab)
    ax[0].set_xlabel("Mean JS divergence to Layer-1 reference")
    ax[0].set_ylabel("Macro-F1 (grouped split)")
    ax[0].legend(frameon=False, loc="lower left")
    cb = fig.colorbar(sc, ax=ax[0])
    cb.set_label("Pre-filter conformance")
    ax[0].set_title("a  Weight grid (66 settings)", loc="left")
    ax[1].scatter(g["coverage_entropy"], g["macro_f1"], c=g["w_l3"], cmap="magma", s=14)
    ax[1].set_xlabel("Normalised diagnostic entropy")
    ax[1].set_ylabel("Macro-F1 (grouped split)")
    ax[1].set_title("b  Coverage versus utility (colour = Layer-3 weight)", loc="left")
    fig.tight_layout()
    save(fig, "fig4_grid")


# Fig 5: ablations -------------------------------------------------------------
def fig_ablation():
    a = j("ablation")
    fus = a["fusion"]
    order = ["selected_pooling", "selected_pooling_no_filter", "f1_only_pooling", "equal_pooling",
             "concatenation", "L1_only", "L2_only", "L3_only"]
    lab = ["Selected", "Selected, no filter", "F1-only weights", "Equal pool", "Concatenation",
           "Layer 1 only", "Layer 2 only", "Layer 3 only"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9))
    for k, (metric, title) in enumerate((("macro_f1", "Macro-F1"), ("normalised_entropy", "Diagnostic entropy"),
                                         ("n_classes_ge_min", "Classes with ≥30 records"))):
        mean = [fus[o][metric]["mean"] for o in order]
        err = [[fus[o][metric]["mean"] - fus[o][metric]["ci_low"] for o in order],
               [fus[o][metric]["ci_high"] - fus[o][metric]["mean"] for o in order]]
        ax[k].barh(lab, mean, xerr=err, color=[C["purple"]] + [C["grey"]] * 7, capsize=1.5)
        ax[k].set_xlabel(title)
        ax[k].set_title("abc"[k], loc="left", fontweight="bold")
        ax[k].invert_yaxis()
        if k:
            ax[k].set_yticklabels([])
    fig.tight_layout()
    save(fig, "fig5_ablation")


# Fig 6: per-class performance -------------------------------------------------
def fig_perclass():
    m = j("main")
    pc = m["per_class_seed0_xgb_grouped"]
    cm = m["confusion_seed0_xgb_grouped"]
    names = cm["classes"]
    mat = np.array(cm["matrix"], float)
    norm = mat / mat.sum(1, keepdims=True)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1, 1.25]})
    order = sorted(names, key=lambda n: pc[n]["f1"])
    y = np.arange(len(order))
    ax[0].barh(y - 0.2, [pc[n]["precision"] for n in order], 0.4, color=C["blue"], label="Precision")
    ax[0].barh(y + 0.2, [pc[n]["recall"] for n in order], 0.4, color=C["orange"], label="Recall")
    ax[0].set_yticks(y, [DXLAB[n] for n in order])
    ax[0].set_xlim(0, 1.05)
    ax[0].legend(frameon=False, loc="lower right")
    ax[0].set_title("a  Per-class precision and recall", loc="left")
    im = ax[1].imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax[1].set_xticks(range(len(names)), [DXLAB[n] for n in names], rotation=90)
    ax[1].set_yticks(range(len(names)), [DXLAB[n] for n in names])
    ax[1].set_xlabel("Predicted")
    ax[1].set_ylabel("True")
    ax[1].set_title("b  Row-normalised confusion matrix", loc="left")
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    fig.tight_layout()
    save(fig, "fig6_perclass")


# Fig 7: conformance tests and baselines ------------------------------------
def fig_tests_baselines():
    c = j("conformance")["tests"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ids = [t["id"] for t in c]
    v = [t["validator_consistency_rate"] * 100 for t in c]
    k = [t["classifier_consistency_rate"] * 100 if t["classifier_consistency_rate"] is not None else np.nan for t in c]
    r = [t["classifier_reaction_rate"] * 100 for t in c]
    x = np.arange(len(ids))
    ax[0].bar(x - 0.27, v, 0.27, color=C["purple"], label="Validator consistency")
    ax[0].bar(x, k, 0.27, color=C["blue"], label="Classifier consistency")
    ax[0].bar(x + 0.27, r, 0.27, color=C["orange"], label="Classifier reaction")
    ax[0].set_xticks(x, ids, rotation=90)
    ax[0].set_ylabel("%")
    ax[0].set_ylim(0, 115)
    ax[0].legend(frameon=False, ncol=1, loc="lower left")
    ax[0].set_title("a  Pre-registered conformance tests", loc="left")
    b = pd.DataFrame(j("baselines")["results"])
    b["label"] = [r["generator"].split(" (")[0] + ("" if pd.isna(r["n_train"]) else f"\n(n={int(r['n_train'])})")
                  for _, r in b.iterrows()]
    ax[1].scatter(b["conformance"] * 100, b["train_generated_test_reference_macro_f1"],
                  c=[C["purple"]] + [C["grey"]] * (len(b) - 1), s=30)
    for _, r in b.iterrows():
        ax[1].annotate(r["label"], (r["conformance"] * 100, r["train_generated_test_reference_macro_f1"]),
                       fontsize=5.5, xytext=(3, 2), textcoords="offset points")
    ax[1].set_xlabel("Records admissible under the constraints (%)")
    ax[1].set_ylabel("Macro-F1, trained on generated,\ntested on reference cohort")
    ax[1].set_title("b  Data-driven generators", loc="left")
    fig.tight_layout()
    save(fig, "fig7_tests_baselines")


if __name__ == "__main__":
    for f in (fig_architecture, fig_enumeration, fig_conformance, fig_grid, fig_ablation, fig_perclass):
        f()
    if (RES / "baselines.json").exists():
        fig_tests_baselines()
    print("figures written to", OUT)
