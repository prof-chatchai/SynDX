"""Additional experiments (results/strengthening/): fair baselines and sensitivity analyses.

  python scripts/revision/run_strengthening.py weights features     # minutes
  python scripts/revision/run_strengthening.py baselines            # SDV generators, 5 seeds

The primary results (results/revision_noresample/) are not touched.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_v2 as P  # noqa: E402
from syndx.phase1_knowledge import criteria_v2 as cv  # noqa: E402

OUT = P.ROOT / "results" / "strengthening"
W = json.loads((P.RESULTS / "grid.json").read_text())["selected_weights"]
BASE_FEATURES, BASE_FEATURIZE = list(P.FEATURES), P.featurize
SEEDS = range(10)
_CACHE = {}


def layers(s):
    if s not in _CACHE:
        _CACHE[s] = P.build_layers(10000, s)
    return _CACHE[s]


def cohort(s, w=W):
    L = layers(s)
    pooled = P.pool([L["L1"], L["L2"], L["L3"]], w, 10000, s)
    final, rep = P.final_cohort(pooled)
    return final, rep


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))


# ------------------------------------------------ weight selection without F1
def weights():
    g = pd.read_csv(P.RESULTS / "grid_multiobjective.csv")
    cols = {"f1": g.macro_f1, "js": -g.mean_js, "entropy": g.coverage_entropy,
            "conformance": g.conformance_pre_filter}
    variants = {"all_four": ["f1", "js", "entropy", "conformance"],
                "without_f1": ["js", "entropy", "conformance"],
                "without_js": ["f1", "entropy", "conformance"],
                "without_entropy": ["f1", "js", "conformance"],
                "without_conformance": ["f1", "js", "entropy"]}
    out, chosen = {}, {}
    for name, keys in variants.items():
        obj = np.c_[[cols[k] for k in keys]].T
        pareto = np.array([not (np.all(obj >= o, 1) & np.any(obj > o, 1)).any() for o in obj])
        norm = (obj - obj.min(0)) / np.where(np.ptp(obj, 0) > 0, np.ptp(obj, 0), 1)
        score = np.where(pareto, norm.min(1), -1)
        order = np.argsort(-score, kind="stable")[:3]
        top = [{"weights": [float(g.w_l1[i]), float(g.w_l2[i]), float(g.w_l3[i])],
                "maximin": float(score[i])} for i in order]
        out[name] = {"objectives": keys, "n_pareto": int(pareto.sum()), "top3": top}
        chosen[name] = tuple(top[0]["weights"])
    ev = {}
    for w in sorted(set(chosen.values())):
        rows = []
        for s in SEEDS:
            final, rep = cohort(s, w)
            cov = P.coverage(final)
            rows.append({"macro_f1": P.evaluate(final, s)["macro_f1"], "conformance": rep["admissible_rate"],
                         "entropy": cov["normalised_entropy"], "n_classes_ge30": cov["n_classes_ge_min"],
                         "n_final": len(final)})
        df = pd.DataFrame(rows)
        ev[str(list(w))] = {c: P.ci95(df[c]) for c in df.columns}
    save("weight_sensitivity", {"note": "same seed-100 grid; test evaluation on seeds 0-9",
                                "variants": out, "ten_seed_evaluation": ev})
    print(json.dumps({"variants": out, "eval": {k: {m: round(v["mean"], 4) for m, v in e.items()}
                                                 for k, e in ev.items()}}, indent=1))


# ------------------------------------------------ feature ablations
def _featurize(drop=(), values=False, indicators=False):
    def f(df):
        X = pd.DataFrame(BASE_FEATURIZE(df), columns=BASE_FEATURES).drop(columns=list(drop))
        neuro = df["neuro"].map(lambda v: np.nan if pd.isna(v) else float(bool(v))).to_numpy(float)
        sbp = df["sbp"].to_numpy(float)
        if values:
            X["sbp"], X["neuro"] = sbp, neuro  # NaN = not recorded (handled by XGBoost)
        if indicators:
            X["sbp_missing"], X["neuro_missing"] = np.isnan(sbp).astype(float), np.isnan(neuro).astype(float)
        return X.to_numpy(float)
    return f


FEATURE_SETS = {"base_21": {}, "without_hearing": {"drop": ["hearing"]},
                "plus_sbp_neuro": {"values": True},
                "plus_missingness_only": {"indicators": True}}


def features():
    rows, per_class = [], []
    for s in SEEDS:
        final, _ = cohort(s)
        l1, _ = cohort(s, (1, 0, 0))
        for data, df in (("selected_pool", final), ("layer1_only", l1)):
            for name, kw in FEATURE_SETS.items():
                if data == "layer1_only" and name == "plus_missingness_only":
                    continue  # Layer 1 has no missing values
                P.featurize = _featurize(**kw)
                try:
                    ev = P.evaluate(df, s)
                finally:
                    P.featurize = BASE_FEATURIZE
                rows.append({"seed": s, "data": data, "features": name, "macro_f1": ev["macro_f1"],
                             "accuracy": ev["accuracy"]})
                per_class.append({"seed": s, "data": data, "features": name,
                                  **{k: v["f1"] for k, v in ev["per_class"].items()}})
    df, pc = pd.DataFrame(rows), pd.DataFrame(per_class)
    df.to_csv(OUT / "feature_ablation_per_seed.csv", index=False)
    summary = {f"{d}|{f}": {"macro_f1": P.ci95(g.macro_f1), "accuracy": P.ci95(g.accuracy)}
               for (d, f), g in df.groupby(["data", "features"])}
    classes = pc.drop(columns="seed").groupby(["data", "features"]).mean()
    save("feature_ablation", {"summary": summary,
                              "per_class_f1": {f"{d}|{f}": r.to_dict() for (d, f), r in classes.iterrows()}})
    for k, v in summary.items():
        print(k, round(v["macro_f1"]["mean"], 4), round(v["macro_f1"]["ci_low"], 4), round(v["macro_f1"]["ci_high"], 4))
    print(classes.T.round(3).to_string())


# ------------------------------------------------ fair baselines
COLS = ["timing", "trigger", "diagnosis", "hit_abnormal", "nystagmus", "skew", "dix_positive",
        "age", "htn", "cvd", "hearing", "migraine", "duration_h", "sex_female"]
BOOL = ["hit_abnormal", "skew", "dix_positive", "htn", "cvd", "hearing", "migraine"]
CAP = 200_000  # maximum generated records per generator and seed
BATCH = 20_000


def prep(df):
    d = df[COLS].copy()
    d[BOOL] = d[BOOL].astype(bool)
    d["log_duration"] = np.log10(d.pop("duration_h").clip(lower=1e-4))
    return d.reset_index(drop=True)


def unprep(d):
    d = d.copy().reset_index(drop=True)
    d["duration_h"] = 10 ** d.pop("log_duration").astype(float)
    d["neuro"] = pd.Series([np.nan] * len(d), dtype=object)
    d["sbp"], d["layer"], d["cell_id"] = np.nan, "baseline", -1
    return d


def reject(sample, target):
    """Draw batches and keep validator-admissible, distinct records until target or cap."""
    kept, drawn, admissible, first = None, 0, 0, None
    while drawn < CAP and (kept is None or len(kept) < target):
        batch = unprep(sample(BATCH))
        ok = cv.check_records(batch)["admissible"].to_numpy()
        if first is None:
            first = batch.iloc[:10000]
        drawn += len(batch)
        admissible += int(ok.sum())
        kept = pd.concat([kept, batch.loc[ok]], ignore_index=True).drop_duplicates(subset=COLS, ignore_index=True)
    return kept.iloc[:target], first, drawn, admissible


def score(ref, data):
    from sklearn.metrics import f1_score
    classes = sorted(set(data.diagnosis) & set(ref.diagnosis))
    cidx = {c: i for i, c in enumerate(classes)}
    g, r = data[data.diagnosis.isin(classes)], ref[ref.diagnosis.isin(classes)]
    m = P.make_model("xgboost", 0)
    m.fit(P.featurize(g), g.diagnosis.map(cidx))
    pred = m.predict(P.featurize(r))
    # F1 over all reference classes: a class the generator never produced scores 0
    f_present = f1_score(r.diagnosis.map(cidx), pred, average=None, labels=list(range(len(classes))))
    fid = P.fidelity(ref, data)
    return {"macro_f1": float(f_present.sum() / ref.diagnosis.nunique()),
            "mean_kl": fid["mean_kl"], "mean_js": fid["mean_js"],
            "mean_wasserstein_std": fid["mean_wasserstein_std"],
            "n_classes": int(data.diagnosis.nunique()),
            "entropy": P.coverage(data)["normalised_entropy"],
            "unique_records": int(len(data[COLS].drop_duplicates()))}


def uniform_sampler(train, seed):
    rng = np.random.default_rng(seed)

    def f(n):
        d = pd.DataFrame({"timing": rng.choice(cv.TIMINGS, n), "trigger": rng.choice(cv.TRIGGERS, n),
                          "diagnosis": rng.choice(cv.DIAGNOSES, n), "nystagmus": rng.choice(cv.NYSTAGMUS, n),
                          "age": rng.integers(18, 101, n).astype(float),
                          "sex_female": rng.integers(0, 2, n).astype(float),
                          "log_duration": rng.uniform(np.log10(5 / 3600), np.log10(8760), n)})
        for b in BOOL:
            d[b] = rng.random(n) < .5
        return d
    return f


def marginal_sampler(train, seed):
    rng = np.random.default_rng(seed)

    def f(n):
        return pd.DataFrame({c: rng.choice(train[c].to_numpy(), n) for c in train.columns})
    return f


def sdv_sampler(name):
    def make(train, seed):
        import torch
        from sdv.metadata import Metadata
        from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer
        np.random.seed(seed)
        torch.manual_seed(seed)
        md = Metadata.detect_from_dataframes({"cohort": train})
        cls, kw = {"GaussianCopula": (GaussianCopulaSynthesizer, {}),
                   "CTGAN": (CTGANSynthesizer, {"epochs": 300, "verbose": False}),
                   "TVAE": (TVAESynthesizer, {"epochs": 300})}[name]
        model = cls(md, **kw)
        model.fit({"cohort": train})

        def f(n):
            x = model.sample(n)
            return x["cohort"] if isinstance(x, dict) else x
        return f
    return make


def baselines():
    seeds = range(5)
    ref, _ = cohort(1000)  # one reference cohort, disjoint generation seed, for every row
    samplers = {"Uniform + validator": uniform_sampler, "Independent marginals + validator": marginal_sampler,
                "GaussianCopula": sdv_sampler("GaussianCopula"), "CTGAN": sdv_sampler("CTGAN"),
                "TVAE": sdv_sampler("TVAE")}
    path = OUT / "fair_baselines_per_seed.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    have = {(r["generator"], r["seed"]) for r in rows}
    for s in seeds:
        train_final, rep = cohort(s)
        target = len(train_final)
        if ("SynDX-Hybrid", s) not in have:
            rows.append({"generator": "SynDX-Hybrid", "variant": "validator filter", "seed": s,
                         "acceptance": rep["admissible_rate"], "drawn": 10000, "target": target,
                         "n_kept": target, **score(ref, train_final)})
        train = prep(train_final)
        for name, make in samplers.items():
            if (name, s) in have:
                continue
            t0 = time.time()
            sample = make(train, s)
            kept, first, drawn, adm = reject(sample, target)
            base = {"generator": name, "seed": s, "drawn": drawn, "target": target,
                    "acceptance": adm / drawn}
            if name not in ("Uniform + validator",):
                rows.append({**base, "variant": "unfiltered", "n_kept": len(first), **score(ref, first)})
            rows.append({**base, "variant": "validator filter", "n_kept": len(kept), **score(ref, kept),
                         "seconds": time.time() - t0})
            pd.DataFrame(rows).to_csv(path, index=False)
            print(s, name, round(adm / drawn, 3), len(kept), round(rows[-1]["macro_f1"], 3),
                  round(time.time() - t0), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    num = ["acceptance", "n_kept", "drawn", "unique_records", "macro_f1", "mean_kl", "mean_js",
           "mean_wasserstein_std", "n_classes", "entropy"]
    save("fair_baselines", {
        "reference": "SynDX cohort of generation seed 1000", "seeds": list(seeds), "cap": CAP,
        "training": "SynDX final cohort of the same seed (14 columns); uniform sampler uses no training data",
        "summary": {f"{g}|{v}": {c: P.ci95(x[c]) for c in num} for (g, v), x in df.groupby(["generator", "variant"])}})


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:]:
        t = time.time()
        {"weights": weights, "features": features, "baselines": baselines}[name]()
        print(f"[{name}] {time.time() - t:.0f}s", flush=True)
