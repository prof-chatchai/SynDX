"""
All experiments for the SciRep revision (constraint set v2).

Sections (each writes results/revision/<name>.json and is skipped if it exists,
unless --force is given):
    grid          multi-objective weight selection (selection seed 100)
    main          10 evaluation seeds (0-9), 3 classifiers, grouped vs random split
    ablation      fusion strategies, Layer-1 sampling mode, legacy Layer-1 sensitivity
    rules         contribution of the placeholder rules
    cpt           Layer-2 parameter-perturbation sensitivity
    conformance   pre-registered criteria-conformance tests
    baselines     SDV generators (GaussianCopula, CTGAN, TVAE)
    completeness  feature completeness / missingness
    export        final cohort CSV with stable case IDs

Run:  python scripts/revision/run_revision_experiments.py [section ...] [--force]
"""

import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_v2 as P  # noqa: E402
from syndx.phase1_knowledge import criteria_v2 as cv  # noqa: E402

OUT = P.RESULTS
N_LAYER = 10000
N_COHORT = 10000
SEEDS = list(range(10))
SELECTION_SEED = 100
REFERENCE_SEED = 999
FORCE = "--force" in sys.argv


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))


def done(name):
    return (OUT / f"{name}.json").exists() and not FORCE


def load(name):
    return json.loads((OUT / f"{name}.json").read_text())


_layer_cache = {}


def layers(seed, mode="diversity", legacy=False):
    key = (seed, mode, legacy)
    if key not in _layer_cache:
        _layer_cache[key] = P.build_layers(N_LAYER, seed, l1_mode=mode, legacy_l1=legacy)
    return _layer_cache[key]


def L3_CONCAT(L):
    """Concatenation keeps its original definition: what 10,000 generated records per layer yield."""
    return int(round(len(L["L3"]) / P.L3_OVERSAMPLE))


def reference():
    return P.build_layer1_v2(N_LAYER, REFERENCE_SEED, "diversity")


def cohort(L, weights, seed):
    pooled = P.pool([L["L1"], L["L2"], L["L3"]], weights, N_COHORT, seed)
    final, rep = P.final_cohort(pooled)
    return pooled, final, rep


# ---------------------------------------------------------------------------
def run_grid():
    if done("grid"):
        return
    L = layers(SELECTION_SEED)
    ref = reference()
    rows = []
    grid = [(a / 10, b / 10, round(1 - a / 10 - b / 10, 1)) for a in range(11) for b in range(11 - a)]
    for w in grid:
        pooled, final, rep = cohort(L, w, SELECTION_SEED)
        ev = P.evaluate(final, SELECTION_SEED, grouped=True)
        fid = P.fidelity(ref, final)
        cov = P.coverage(final)
        rows.append({"w_l1": w[0], "w_l2": w[1], "w_l3": w[2], "macro_f1": ev["macro_f1"],
                     "mean_js": fid["mean_js"], "mean_kl": fid["mean_kl"],
                     "mean_wasserstein_std": fid["mean_wasserstein_std"],
                     "coverage_entropy": cov["normalised_entropy"],
                     "n_classes_ge30": cov["n_classes_ge_min"],
                     "conformance_pre_filter": rep["admissible_rate"],
                     "n_final": len(final)})
    df = pd.DataFrame(rows)
    # objectives: maximise F1, entropy, conformance; minimise JS
    obj = np.c_[df["macro_f1"], -df["mean_js"], df["coverage_entropy"], df["conformance_pre_filter"]]
    pareto = np.ones(len(df), bool)
    for i in range(len(df)):
        dom = np.all(obj >= obj[i], axis=1) & np.any(obj > obj[i], axis=1)
        pareto[i] = not dom.any()
    norm = (obj - obj.min(0)) / np.where(np.ptp(obj, 0) > 0, np.ptp(obj, 0), 1)
    df["pareto"] = pareto
    df["maximin_score"] = norm.min(1)
    sel = df[df["pareto"]].sort_values("maximin_score", ascending=False).iloc[0]
    f1sel = df.sort_values("macro_f1", ascending=False).iloc[0]
    df.to_csv(OUT / "grid_multiobjective.csv", index=False)
    save("grid", {
        "selection_seed": SELECTION_SEED, "reference": "independent Layer-1 v2 sample (seed 999)",
        "selection_rule": "Pareto set over (macro-F1 up, mean JS down, coverage entropy up, "
                          "pre-filter conformance up); pick max of the minimum min-max-normalised objective",
        "n_grid": len(df), "n_pareto": int(pareto.sum()),
        "selected_weights": [float(sel.w_l1), float(sel.w_l2), float(sel.w_l3)],
        "selected_row": sel.to_dict(),
        "f1_only_weights": [float(f1sel.w_l1), float(f1sel.w_l2), float(f1sel.w_l3)],
        "f1_only_row": f1sel.to_dict(),
    })


def selected_weights():
    return load("grid")["selected_weights"]


# ---------------------------------------------------------------------------
def run_main():
    if done("main"):
        return
    w = selected_weights()
    ref = reference()
    recs, per_class_seed0, cm_seed0 = [], None, None
    for s in SEEDS:
        L = layers(s)
        pooled, final, rep = cohort(L, w, s)
        fid = P.fidelity(ref, final)
        cov = P.coverage(final)
        for model in ("xgboost", "logistic", "majority"):
            for grouped in (True, False):
                ev = P.evaluate(final, s, grouped=grouped, model=model)
                recs.append({"seed": s, "model": model, "split": "grouped" if grouped else "random",
                             **{k: ev[k] for k in ("macro_f1", "macro_precision", "macro_recall",
                                                   "balanced_accuracy", "accuracy", "roc_auc_macro_ovr",
                                                   "n_train", "n_test")}})
                if s == 0 and model == "xgboost" and grouped:
                    per_class_seed0, cm_seed0 = ev["per_class"], {"classes": ev["classes"],
                                                                  "matrix": ev["confusion_matrix"]}
        recs[-1].update({})
        recs.append({"seed": s, "model": "_cohort", "split": "-",
                     "conformance_pre_filter": rep["admissible_rate"], "n_final": len(final),
                     **{f"fid_{k}": v for k, v in fid.items() if k != "n_features"},
                     **{f"cov_{k}": v for k, v in cov.items()},
                     "l3_unknown_fraction": L["meta"]["l3_unknown_fraction"]})
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "main_per_seed.csv", index=False)
    summary = {}
    for (model, sp), g in df[df.model != "_cohort"].groupby(["model", "split"]):
        summary[f"{model}|{sp}"] = {m: P.ci95(g[m]) for m in
                                    ("macro_f1", "macro_precision", "macro_recall", "balanced_accuracy",
                                     "accuracy", "roc_auc_macro_ovr")}
    coh = df[df.model == "_cohort"]
    summary["cohort"] = {c: P.ci95(coh[c]) for c in coh.columns
                         if c not in ("seed", "model", "split") and coh[c].notna().all()}
    # per-class across seeds (xgboost grouped) is recomputed for seed 0 only; mean over seeds below
    save("main", {"weights": w, "seeds": SEEDS, "summary": summary,
                  "per_class_seed0_xgb_grouped": per_class_seed0, "confusion_seed0_xgb_grouped": cm_seed0})


# ---------------------------------------------------------------------------
def run_ablation():
    if done("ablation"):
        return
    g = load("grid")
    w_sel, w_f1 = g["selected_weights"], g["f1_only_weights"]
    ref = reference()
    rows = []
    strategies = {"selected_pooling": w_sel, "f1_only_pooling": w_f1, "equal_pooling": [1, 1, 1],
                  "L1_only": [1, 0, 0], "L2_only": [0, 1, 0], "L3_only": [0, 0, 1]}
    for s in SEEDS:
        L = layers(s)
        for name, w in strategies.items():
            pooled, final, rep = cohort(L, w, s)
            ev = P.evaluate(final, s, grouped=True)
            rows.append({"seed": s, "strategy": name, "macro_f1": ev["macro_f1"],
                         "balanced_accuracy": ev["balanced_accuracy"],
                         "conformance_pre_filter": rep["admissible_rate"],
                         **P.fidelity(ref, final), **P.coverage(final), "n_final": len(final)})
        conc = P.concatenate([L["L1"].iloc[:N_LAYER], L["L2"].iloc[:N_LAYER], L["L3"].iloc[:L3_CONCAT(L)]], s)
        final, rep = P.final_cohort(conc)
        ev = P.evaluate(final, s, grouped=True)
        rows.append({"seed": s, "strategy": "concatenation", "macro_f1": ev["macro_f1"],
                     "balanced_accuracy": ev["balanced_accuracy"],
                     "conformance_pre_filter": rep["admissible_rate"],
                     **P.fidelity(ref, final), **P.coverage(final), "n_final": len(final)})
        # no conformance filter (selected weights)
        pooled = P.pool([L["L1"], L["L2"], L["L3"]], w_sel, N_COHORT, s)
        ev = P.evaluate(pooled, s, grouped=True)
        _, rep = P.conformance(pooled)
        rows.append({"seed": s, "strategy": "selected_pooling_no_filter", "macro_f1": ev["macro_f1"],
                     "balanced_accuracy": ev["balanced_accuracy"],
                     "conformance_pre_filter": rep["admissible_rate"],
                     **P.fidelity(ref, pooled), **P.coverage(pooled), "n_final": len(pooled)})
    fus = pd.DataFrame(rows)
    fus.to_csv(OUT / "ablation_fusion_per_seed.csv", index=False)
    fus_sum = {k: {m: P.ci95(v[m]) for m in ("macro_f1", "balanced_accuracy", "conformance_pre_filter",
                                              "mean_js", "mean_kl", "mean_wasserstein_std",
                                              "normalised_entropy", "n_classes_ge_min", "n_final")}
               for k, v in fus.groupby("strategy")}

    # Layer-1 sampling mode
    drows = []
    for s in SEEDS:
        for mode in ("diversity", "proportional"):
            l1 = P.build_layer1_v2(int(round(P.L12_OVERSAMPLE * N_LAYER)), s, mode)
            c = l1["diagnosis"].value_counts().reindex(cv.DIAGNOSES).fillna(0)
            L = dict(layers(s))
            L["L1"] = l1
            pooled, final, rep = cohort(L, w_sel, s)
            ev = P.evaluate(final, s, grouped=True)
            drows.append({"seed": s, "mode": mode,
                          "l1_distinct_cells": int(l1["cell_id"].nunique()),
                          "l1_cell_coverage_of_valid": float(l1["cell_id"].nunique() / len(P.valid_cells())),
                          "l1_normalised_entropy": P.coverage(l1)["normalised_entropy"],
                          "l1_min_class_count": int(c.min()),
                          "l1_classes_ge30": int((c >= 30).sum()),
                          "fused_macro_f1": ev["macro_f1"],
                          "fused_per_class_f1_min": float(min(v["f1"] for v in ev["per_class"].values()))})
    div = pd.DataFrame(drows)
    div.to_csv(OUT / "ablation_diversity_per_seed.csv", index=False)
    div_sum = {k: {m: P.ci95(v[m]) for m in div.columns if m not in ("seed", "mode")}
               for k, v in div.groupby("mode")}

    # Legacy Layer-1 sensitivity (5 seeds)
    lrows = []
    for s in SEEDS[:5]:
        leg = P.build_layer1_legacy(N_LAYER, s)
        _, leg_rep = P.conformance(leg)
        L = dict(layers(s))
        L["L1"] = leg
        pooled = P.pool([L["L1"], L["L2"], L["L3"]], w_sel, N_COHORT, s)
        _, rep_unf = P.conformance(pooled)
        ev_unf = P.evaluate(pooled, s, grouped=True)
        lrows.append({"seed": s, "legacy_l1_admissible_under_v2": leg_rep["admissible_rate"],
                      "legacy_fused_admissible_under_v2": rep_unf["admissible_rate"],
                      "legacy_fused_macro_f1_unfiltered": ev_unf["macro_f1"],
                      "legacy_l1_violations": leg_rep["per_constraint_violation_rate"]})
    leg = pd.DataFrame(lrows)
    leg_sum = {m: P.ci95(leg[m]) for m in ("legacy_l1_admissible_under_v2",
                                           "legacy_fused_admissible_under_v2",
                                           "legacy_fused_macro_f1_unfiltered")}
    leg_viol = pd.DataFrame(list(leg["legacy_l1_violations"])).mean().to_dict()
    prev = json.loads((P.ROOT / "results" / "metrics_full_pipeline.json").read_text())
    save("ablation", {"fusion": fus_sum, "diversity": div_sum,
                      "diversity_sampling_probability": {
                          "diversity": "P(cell) = 1 / (K * n_d), K = 14 diagnoses, n_d = valid cells of d",
                          "proportional": "P(cell) = 1 / N, N = all valid cells"},
                      "legacy_l1_sensitivity": leg_sum, "legacy_l1_mean_violation_rate": leg_viol,
                      "previous_version_reported": prev})


# ---------------------------------------------------------------------------
def _patient_dicts(raw):
    out = []
    for r in raw.itertuples(index=False):
        d = {"timing_pattern": r.timing_pattern, "trigger_type": r.trigger_type, "age": r.age,
             "sex": r.sex, "hypertension": bool(r.hypertension), "diabetes": bool(r.diabetes),
             "atrial_fibrillation": bool(r.atrial_fibrillation),
             "migraine_history": bool(r.migraine_history), "duration_hours": float(r.duration_hours),
             "severity_score": int(r.severity_score), "nausea_vomiting": bool(r.nausea_vomiting),
             "hearing_loss": bool(r.hearing_loss), "tinnitus": bool(r.tinnitus),
             "hit_abnormal": bool(r.hit_abnormal), "nystagmus_type": r.nystagmus_type,
             "nystagmus_peripheral": r.nystagmus_type == "peripheral",
             "skew_deviation": bool(r.skew_deviation),
             "dix_hallpike_positive": str(r.dix_hallpike_positive) != "negative",
             "focal_neurological_signs": bool(r.focal_neurological_signs),
             "cvd_risk": bool(r.cvd_risk), "hints_central": bool(r.hints_central),
             "spontaneous_onset": bool(r.spontaneous_onset), "episodic_vertigo": bool(r.episodic_vertigo),
             "headache_present": bool(r.headache_present)}
        out.append(d)
    return out


def run_rules():
    if done("rules"):
        return
    from syndx.syndx_temp.layer3_rules.rule_engine import RuleBasedExpertSystem
    _, raw, gen = P.build_layer3(3000, 0)
    pats = _patient_dicts(raw)
    named = RuleBasedExpertSystem(random_seed=0, include_placeholder_rules=False)
    full = RuleBasedExpertSystem(random_seed=0, include_placeholder_rules=True)
    only_ph = RuleBasedExpertSystem(random_seed=0, include_placeholder_rules=True)
    only_ph.rules = [r for r in only_ph.rules if r["id"].startswith("generic_rule")]
    a = [named._apply_rules(p)[0] for p in pats]
    b = [full._apply_rules(p)[0] for p in pats]
    c = [only_ph._apply_rules(p)[0] for p in pats]
    legacy6 = RuleBasedExpertSystem(random_seed=0, include_placeholder_rules=False)
    legacy6.rules = legacy6.rules[:6]
    d = [legacy6._apply_rules(p)[0] for p in pats]
    save("rules", {"n_records": len(pats), "n_named_rules": len(named.rules),
                   "n_rules_with_placeholders": len(full.rules),
                   "n_placeholder_rules": len(only_ph.rules),
                   "label_agreement_named_vs_with_placeholders": float(np.mean(np.array(a) == np.array(b))),
                   "records_where_any_placeholder_fired": int(sum(x != "unknown" for x in c)),
                   "unknown_rate_named": float(np.mean(np.array(a) == "unknown")),
                   "unknown_rate_original6": float(np.mean(np.array(d) == "unknown")),
                   "label_distribution_named": pd.Series(a).value_counts().to_dict(),
                   "label_distribution_original6": pd.Series(d).value_counts().to_dict()})


# ---------------------------------------------------------------------------
class _PerturbedRandom:
    """Proxy for numpy.random: every probability vector passed to choice() is
    replaced by one Dirichlet draw with concentration kappa * p, drawn once per
    distinct nominal vector (so a parameter keeps one perturbed value per replicate)."""

    def __init__(self, kappa, seed):
        self.kappa, self.rng, self.cache = kappa, np.random.default_rng(seed), {}

    def choice(self, a, size=None, replace=True, p=None):
        if p is not None:
            key = tuple(np.round(p, 6))
            if key not in self.cache:
                self.cache[key] = self.rng.dirichlet(self.kappa * np.asarray(p, float) + 1e-6)
            p = self.cache[key]
        return np.random.choice(a, size=size, replace=replace, p=p)

    def __getattr__(self, name):
        return getattr(np.random, name)


class _NP:
    def __init__(self, rnd):
        self.random = rnd

    def __getattr__(self, name):
        return getattr(np, name)


def run_cpt():
    if done("cpt"):
        return
    w = selected_weights()
    base_l2, _ = P.build_layer2(N_LAYER, 0)
    base_dist = base_l2["diagnosis"].value_counts(normalize=True)
    L0 = layers(0)
    rows = []
    for kappa in (100, 30, 10):
        for rep in range(5):
            l2, _ = P.build_layer2(N_LAYER, 0, rng_module_patch=_NP(_PerturbedRandom(kappa, 1000 + rep)))
            dist = l2["diagnosis"].value_counts(normalize=True)
            idx = sorted(set(dist.index) | set(base_dist.index))
            p_, q_ = base_dist.reindex(idx).fillna(1e-9), dist.reindex(idx).fillna(1e-9)
            m = 0.5 * (p_ + q_)
            js = float(0.5 * np.sum(p_ * np.log(p_ / m)) + 0.5 * np.sum(q_ * np.log(q_ / m)))
            _, crep = P.conformance(l2)
            L = dict(L0)
            L["L2"] = l2
            pooled, final, frep = cohort(L, w, 0)
            ev = P.evaluate(final, 0, grouped=True)
            # equal weights keep Layer 2 in the cohort (the selected weights give it 0)
            _, final_eq, frep_eq = cohort(L, [1, 1, 1], 0)
            ev_eq = P.evaluate(final_eq, 0, grouped=True)
            rows.append({"kappa": kappa, "rep": rep, "l2_dx_js_vs_nominal": js,
                         "l2_admissible_rate": crep["admissible_rate"],
                         "fused_conformance_pre_filter": frep["admissible_rate"],
                         "fused_macro_f1": ev["macro_f1"], "fused_n_final": len(final),
                         "equal_conformance_pre_filter": frep_eq["admissible_rate"],
                         "equal_macro_f1": ev_eq["macro_f1"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cpt_sensitivity.csv", index=False)
    _, nrep = P.conformance(base_l2)
    pooled, final, frep = cohort(L0, w, 0)
    ev0 = P.evaluate(final, 0, grouped=True)
    _, final_eq, frep_eq = cohort(L0, [1, 1, 1], 0)
    ev0_eq = P.evaluate(final_eq, 0, grouped=True)
    save("cpt", {"method": "Dirichlet perturbation of every probability vector in Layer 2 "
                           "(concentration kappa * p); scalar probabilities not perturbed",
                 "note": "selected weights give Layer 2 a small share; the equal-weight cohort "
                         "shows a larger share",
                 "nominal": {"l2_admissible_rate": nrep["admissible_rate"],
                             "fused_macro_f1": ev0["macro_f1"],
                             "equal_conformance_pre_filter": frep_eq["admissible_rate"],
                             "equal_macro_f1": ev0_eq["macro_f1"]},
                 "by_kappa": {int(k): {m: P.ci95(g[m]) for m in df.columns if m not in ("kappa", "rep")}
                              for k, g in df.groupby("kappa")}})


# ---------------------------------------------------------------------------
def run_conformance():
    if done("conformance"):
        return
    spec = json.loads((Path(__file__).parent / "preregistered_conformance_tests.json").read_text())
    w = selected_weights()
    L = layers(0)
    _, final, _ = cohort(L, w, 0)
    ev = P.evaluate(final, 0, grouped=True, return_model=True)
    model, names, te, frame = ev["_model"], ev["_names"], ev["_test_index"], ev["_frame"]
    test_df = frame.iloc[te].reset_index(drop=True)
    results = []
    for t in spec["tests"]:
        pop = test_df[test_df["diagnosis"] == t["diagnosis"]].reset_index(drop=True)
        n = len(pop)
        if n == 0 or t["diagnosis"] not in names:
            results.append({"id": t["id"], "n": n, "note": "no test records for this class"})
            continue
        pert = pop.copy()
        for k, v in t["perturbation"].items():
            pert[k] = v
        before = cv.check_records(pop)["admissible"].to_numpy()
        after_adm = {}
        for dx in t["expected_admissible"]:
            tmp = pert.copy()
            tmp["diagnosis"] = dx
            after_adm[dx] = cv.check_records(tmp)["admissible"].to_numpy()
        orig_after = cv.check_records(pert)["admissible"].to_numpy()
        reaction = float(np.mean(before != orig_after))
        consistent = np.ones(n, bool)
        for dx, exp in t["expected_admissible"].items():
            consistent &= after_adm[dx] == exp
        p0 = model.predict_proba(P.featurize(pop))
        p1 = model.predict_proba(P.featurize(pert))
        ti = names.index(t["classifier_target"])
        delta = p1[:, ti] - p0[:, ti]
        if t["classifier_direction"] == "decrease":
            c_cons = float(np.mean(delta < 0))
        elif t["classifier_direction"] == "increase":
            c_cons = float(np.mean(delta > 0))
        else:
            c_cons = None
        results.append({"id": t["id"], "criterion": t["criterion"], "diagnosis": t["diagnosis"], "n": n,
                        "validator_reaction_rate": reaction,
                        "validator_consistency_rate": float(consistent.mean()),
                        "classifier_reaction_rate": float(np.mean(p0.argmax(1) != p1.argmax(1))),
                        "classifier_consistency_rate": c_cons,
                        "classifier_expected_direction": t["classifier_direction"],
                        "mean_delta_p_target": float(delta.mean())})
    save("conformance", {"spec_file": "scripts/revision/preregistered_conformance_tests.json",
                         "model": "XGBoost trained on the grouped training split of the seed-0 final cohort",
                         "tests": results})


def run_t08b():
    """POST-HOC T08b (not pre-registered). Original T08 only overwrote age/htn/cvd on existing
    stroke records and never constructed the central-HINTS pattern it claims to test, so its
    0.0 reaction rate is vacuous. T08b builds an explicit admissible central pattern first."""
    if done("conformance_T08b"):
        return
    w = selected_weights()
    _, final, _ = cohort(layers(0), w, 0)
    ev = P.evaluate(final, 0, grouped=True, return_model=True)
    model, names, te, frame = ev["_model"], ev["_names"], ev["_test_index"], ev["_frame"]
    pop = frame.iloc[te].reset_index(drop=True)
    pop = pop[pop["diagnosis"] == "stroke"].reset_index(drop=True)
    base = pop.copy()
    base["timing"], base["trigger"] = "acute", "spontaneous"
    base["nystagmus"], base["hit_abnormal"], base["skew"] = "central", False, True
    base["dix_positive"] = False
    base["duration_h"] = 48.0
    ti = names.index("stroke")
    out = {"post_hoc": True, "n": len(base), "note": "T08b is post-hoc; preregistered T08 is unchanged and reported separately",
           "admissible_before_age_risk_perturbation": float(cv.check_records(base)["admissible"].mean()),
           "variants": {}}
    p0 = model.predict_proba(P.featurize(base))[:, ti]
    for label, pert in (("age35_norisk", {"age": 35, "htn": False, "cvd": False}),
                        ("age80_risk", {"age": 80, "htn": True, "cvd": True})):
        q = base.copy()
        for k, v in pert.items():
            q[k] = v
        p1 = model.predict_proba(P.featurize(q))[:, ti]
        out["variants"][label] = {"validator_admissible_rate": float(cv.check_records(q)["admissible"].mean()),
                                  "mean_p_stroke_before": float(p0.mean()), "mean_p_stroke_after": float(p1.mean()),
                                  "classifier_argmax_stroke_after": float(np.mean(model.predict_proba(P.featurize(q)).argmax(1) == ti))}
    save("conformance_T08b", out)


# ---------------------------------------------------------------------------
def run_baselines():
    if done("baselines"):
        return
    from sdv.metadata import Metadata
    from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer
    w = selected_weights()
    _, train_pool, _ = cohort(layers(0), w, 0)
    _, ref, _ = cohort(layers(1), w, 1)
    _, syndx_out, _ = cohort(layers(2), w, 2)
    cols = ["timing", "trigger", "diagnosis", "hit_abnormal", "nystagmus", "skew", "dix_positive",
            "age", "htn", "cvd", "hearing", "migraine", "duration_h", "sex_female"]

    def prep(df):
        d = df[cols].copy()
        for c in ("hit_abnormal", "skew", "dix_positive", "htn", "cvd", "hearing", "migraine"):
            d[c] = d[c].astype(bool)
        d["log_duration"] = np.log10(d.pop("duration_h").clip(lower=1e-4))
        return d

    def unprep(d):
        d = d.copy()
        d["duration_h"] = 10 ** d.pop("log_duration")
        d["neuro"] = pd.Series([np.nan] * len(d), dtype=object)
        d["sbp"] = np.nan
        d["layer"] = "baseline"
        d["cell_id"] = -1
        return d

    def score(name, gen_df, n_train):
        chk, rep = P.conformance(gen_df)
        fid = P.fidelity(ref, gen_df)
        cov = P.coverage(gen_df)
        # train on generated data, test on the independent reference cohort
        from sklearn.metrics import f1_score
        g = gen_df[gen_df["diagnosis"].isin(ref["diagnosis"].unique())]
        classes = sorted(set(g["diagnosis"]) & set(ref["diagnosis"]))
        g = g[g["diagnosis"].isin(classes)]
        r = ref[ref["diagnosis"].isin(classes)]
        cidx = {c: i for i, c in enumerate(classes)}
        m = P.make_model("xgboost", 0)
        m.fit(P.featurize(g), g["diagnosis"].map(cidx))
        pred = m.predict(P.featurize(r))
        f1 = float(f1_score(r["diagnosis"].map(cidx), pred, average="macro", labels=list(range(len(classes)))))
        return {"generator": name, "n_train": n_train, "conformance": rep["admissible_rate"],
                "violations": rep["per_constraint_violation_rate"], **fid, **cov,
                "train_generated_test_reference_macro_f1": f1}

    rows = [score("SynDX-Hybrid (independent run, seed 2)", syndx_out, None)]
    for n_train in (1000, len(train_pool)):
        tr = prep(train_pool.sample(n=min(n_train, len(train_pool)), random_state=0))
        md = Metadata.detect_from_dataframes({"cohort": tr})
        for name, cls, kw in (("GaussianCopula", GaussianCopulaSynthesizer, {}),
                              ("CTGAN", CTGANSynthesizer, {"epochs": 300, "verbose": False}),
                              ("TVAE", TVAESynthesizer, {"epochs": 300})):
            t0 = time.time()
            np.random.seed(0)
            import torch
            torch.manual_seed(0)
            synth = cls(md, **kw)
            synth.fit({"cohort": tr})          # SDV 2.2 requires {table_name: DataFrame}
            smp = synth.sample(N_COHORT)
            if isinstance(smp, dict):
                smp = smp["cohort"]
            gen = unprep(smp)
            r = score(name, gen, len(tr))
            r["fit_seconds"] = time.time() - t0
            rows.append(r)
    save("baselines", {"training_data": "criteria-conformant SynDX final cohort (seed 0), "
                                        "n = 1000 and full cohort",
                       "reference": "independent SynDX final cohort (seed 1)",
                       "note": "No real patient data are used. The reference is itself generated under "
                               "the same criteria, so these numbers measure conformance and internal "
                               "fidelity, not clinical realism.",
                       "results": rows})


# ---------------------------------------------------------------------------
def run_completeness():
    if done("completeness"):
        return
    from syndx.phase1_knowledge.archetype_generator import ArchetypeGenerator
    arch = ArchetypeGenerator(random_seed=0).generate_archetypes(n_target=2000)
    F = np.vstack([a.features for a in arch])
    var = F.var(0)
    _, raw2 = P.build_layer2(2000, 0)
    _, raw3, _ = P.build_layer3(2000, 0)
    L = layers(0)
    miss = {}
    for k in ("L1", "L2", "L3"):
        miss[k] = {c: float(L[k][c].isna().mean()) for c in P.CANON_COLS}
    save("completeness", {
        "legacy_150dim_vector": {"n_dims": int(F.shape[1]), "n_populated_nonzero_variance": int((var > 0).sum()),
                                 "n_constant_or_zero": int((var == 0).sum())},
        "layer2_raw_columns": int(raw2.shape[1]),
        "layer2_uniform_filler_columns": int(sum(c.startswith("bayesian_feature_") for c in raw2.columns)),
        "layer3_raw_columns": int(raw3.shape[1]),
        "layer3_uniform_filler_columns": int(sum(c.startswith("rule_feature_") for c in raw3.columns)),
        "canonical_schema_columns": P.CANON_COLS, "classifier_features": P.FEATURES,
        "canonical_missingness_by_layer": miss,
        "note": "filler columns are i.i.d. Uniform(0,1) draws with no clinical meaning; they are excluded "
                "from the canonical schema and from every analysis in the revision"})


def run_export():
    if done("export"):
        return
    w = selected_weights()
    _, final, rep = cohort(layers(0), w, 0)
    out = final.copy()
    out.insert(0, "case_id", [f"SYNDX-{i + 1:06d}" for i in range(len(out))])
    path = OUT / "final_cohort.csv"
    out.to_csv(path, index=False)
    save("export", {"path": "results/revision_noresample/final_cohort.csv", "n": len(out), "seed": 0, "weights": w,
                    "size_bytes": path.stat().st_size,
                    "class_counts": out["diagnosis"].value_counts().to_dict()})


SECTIONS = {"grid": run_grid, "main": run_main, "ablation": run_ablation, "rules": run_rules,
            "cpt": run_cpt, "conformance": run_conformance, "t08b": run_t08b, "baselines": run_baselines,
            "completeness": run_completeness, "export": run_export}

if __name__ == "__main__":
    wanted = [a for a in sys.argv[1:] if not a.startswith("--")] or list(SECTIONS)
    for name in wanted:
        t0 = time.time()
        SECTIONS[name]()
        print(f"[{name}] {time.time() - t0:.0f}s", flush=True)
