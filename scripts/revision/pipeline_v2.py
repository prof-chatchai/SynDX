"""
Shared pipeline for the SciRep revision experiments (constraint set v2).

Every layer is projected onto one canonical record schema (criteria_v2) and one
14-class diagnosis taxonomy. The merged cohort is built by weighted
proportional pooling, then checked with the same validator that defines the
constraints; only admissible records are kept in the final cohort.
"""

import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import logging  # noqa: E402

logging.disable(logging.INFO)

from scipy.stats import wasserstein_distance  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,  # noqa: E402
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from syndx.phase1_knowledge import criteria_v2 as cv  # noqa: E402

# No-resampling protocol: results go to a new folder; results/revision/ (resampled cohort) is kept.
RESULTS = ROOT / "results" / "revision_noresample"
VALID_CELLS_CSV = RESULTS / "valid_cells_v2.csv.gz"
CANON_COLS = ["timing", "trigger", "diagnosis", "hit_abnormal", "nystagmus", "skew",
              "dix_positive", "neuro", "age", "htn", "cvd", "hearing", "migraine",
              "duration_h", "sbp", "sex_female"]
FEATURES = ["age", "sex_female", "timing_acute", "timing_episodic", "timing_chronic",
            "trig_spontaneous", "trig_positional", "trig_head_movement", "trig_other",
            "log_duration", "hearing", "hit_abnormal", "nys_none", "nys_peripheral",
            "nys_central", "nys_positional", "skew", "dix_positive", "htn", "cvd", "migraine"]
CLASS_MIN = 10
# Layer 3 drops unlabelled records (about half), so it is generated at 3x the request;
# every quota can then be filled without sampling with replacement.
L3_OVERSAMPLE = 3.0
# Layers 1 and 2 contain a few exact duplicates, so they get a 10% margin.
L12_OVERSAMPLE = 1.1

# ---------------------------------------------------------------------------
# Layer 1 (v2): sampling from the enumerated valid cells
# ---------------------------------------------------------------------------
_CELLS = None


def valid_cells() -> pd.DataFrame:
    global _CELLS
    if _CELLS is None:
        if VALID_CELLS_CSV.exists():
            _CELLS = pd.read_csv(VALID_CELLS_CSV)
        else:
            _CELLS = cv.enumerate_valid_cells()
        _CELLS = _CELLS.reset_index(drop=True)
        _CELLS["cell_id"] = np.arange(len(_CELLS))
    return _CELLS


def sampling_probabilities(cells: pd.DataFrame, mode: str) -> np.ndarray:
    """mode='diversity': P(cell) = 1 / (K * n_d)  (uniform over the K diagnoses,
    then uniform over the n_d valid cells of diagnosis d).
    mode='proportional': P(cell) = 1 / N  (uniform over all N valid cells)."""
    if mode == "proportional":
        return np.full(len(cells), 1.0 / len(cells))
    n_d = cells.groupby("diagnosis")["cell_id"].transform("count").to_numpy(float)
    k = cells["diagnosis"].nunique()
    return 1.0 / (k * n_d)


def _instantiate(cells: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n = len(cells)
    df = cells.copy()
    band = df["age_band"].map({b: i for i, b in enumerate(cv.AGE_LABELS)}).to_numpy()
    lo = np.asarray(cv.AGE_EDGES[:-1])[band]
    hi = np.asarray(cv.AGE_EDGES[1:])[band]
    df["age"] = rng.integers(lo, hi)
    dband = df["duration_band"].map({b: i for i, b in enumerate(cv.DURATION_LABELS)}).to_numpy()
    lo = np.asarray(cv.DURATION_EDGES_H[:-1])[dband].copy()
    hi = np.asarray(cv.DURATION_EDGES_H[1:])[dband].copy()
    lo[dband == 0] = 5 / 3600  # shortest attack: 5 s
    last = dband == len(cv.DURATION_LABELS) - 1
    chronic = df["timing"].to_numpy() == "chronic"
    lo[last & chronic], hi[last & chronic] = 2160.0, 8760.0  # 3-12 months
    lo[last & ~chronic], hi[last & ~chronic] = 72.0, 336.0
    df["duration_h"] = np.exp(rng.uniform(np.log(lo), np.log(hi * 0.999)))
    low = df["sbp_band"].to_numpy() == "<=120"
    df["sbp"] = np.where(low, rng.integers(85, 121, n), rng.integers(121, 181, n)).astype(float)
    df["sex_female"] = (rng.random(n) < 0.55).astype(float)
    df["neuro"] = df["neuro"].astype(object)
    return df


def build_layer1_v2(n: int, seed: int, mode: str = "diversity") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cells = valid_cells()
    p = sampling_probabilities(cells, mode)
    idx = rng.choice(len(cells), size=n, replace=True, p=p / p.sum())
    df = _instantiate(cells.iloc[idx].reset_index(drop=True), rng)
    df["layer"] = "L1"
    return df[CANON_COLS + ["cell_id", "layer"]]


# ---------------------------------------------------------------------------
# Legacy Layer 1 (phase-1 generator, legacy constraints) for sensitivity runs
# ---------------------------------------------------------------------------
def build_layer1_legacy(n: int, seed: int) -> pd.DataFrame:
    from syndx.phase1_knowledge.archetype_generator import ArchetypeGenerator
    gen = ArchetypeGenerator(random_seed=seed)
    arch = gen.generate_archetypes(n_target=n)
    rows = []
    for a in arch:
        e = a.examination
        rows.append({
            "timing": a.timing.value, "trigger": a.trigger.value,
            "diagnosis": cv.to_canonical(a.diagnosis.value),
            "hit_abnormal": e.head_impulse_test != "normal",
            "nystagmus": e.nystagmus_type if e.nystagmus_type in cv.NYSTAGMUS else "none",
            "skew": bool(e.test_of_skew), "dix_positive": e.dix_hallpike_result != "negative",
            "neuro": bool(e.neurological_signs), "age": a.age, "htn": a.has_hypertension,
            "cvd": a.has_cardiovascular_disease, "hearing": a.hearing_loss or a.tinnitus,
            "migraine": a.has_migraine_history, "duration_h": a.symptom_duration_hours,
            "sbp": float(e.blood_pressure_systolic), "sex_female": float(a.gender == "F"),
        })
    df = pd.DataFrame(rows)
    df["neuro"] = df["neuro"].astype(object)
    df["cell_id"] = -1
    df["layer"] = "L1_legacy"
    return df[CANON_COLS + ["cell_id", "layer"]]


# ---------------------------------------------------------------------------
# Layers 2 and 3
# ---------------------------------------------------------------------------
_TRIG = {"stress": "other"}


def _canon_from_l23(df: pd.DataFrame, layer: str) -> pd.DataFrame:
    out = pd.DataFrame({
        "timing": df["timing_pattern"].astype(str),
        "trigger": df["trigger_type"].astype(str).replace(_TRIG),
        "diagnosis": df["diagnosis"].astype(str).map(cv.to_canonical),
        "hit_abnormal": df["hit_abnormal"].astype(bool),
        "nystagmus": df["nystagmus_type"].astype(str).replace({"direction_changing": "central"}),
        "skew": df["skew_deviation"].astype(bool),
        "dix_positive": df["dix_hallpike_positive"].astype(str).ne("negative")
        if df["dix_hallpike_positive"].dtype == object else df["dix_hallpike_positive"].astype(bool),
        "neuro": df["focal_neurological_signs"].astype(object) if "focal_neurological_signs" in df
        else pd.Series([np.nan] * len(df), dtype=object),
        "age": df["age"].astype(float),
        "htn": df["hypertension"].astype(bool),
        "cvd": df["atrial_fibrillation"].astype(bool),
        "hearing": df["hearing_loss"].astype(bool) | df["tinnitus"].astype(bool),
        "migraine": df["migraine_history"].astype(bool),
        "duration_h": df["duration_hours"].astype(float),
        "sbp": np.nan,
        "sex_female": (df["sex"].astype(str) == "F").astype(float),
    })
    out.index = range(len(out))
    out["cell_id"] = -1
    out["layer"] = layer
    return out


def build_layer2(n: int, seed: int, rng_module_patch=None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    from syndx.syndx_temp.layer2_bayesian import bayesian_network as bn
    np.random.seed(seed)
    if rng_module_patch is not None:
        orig = bn.np
        bn.np = rng_module_patch
        try:
            raw = bn.BayesianNetworkGenerator(n_nodes=45, random_seed=seed).generate_samples(n)
        finally:
            bn.np = orig
    else:
        raw = bn.BayesianNetworkGenerator(n_nodes=45, random_seed=seed).generate_samples(n)
    return _canon_from_l23(raw, "L2"), raw


def build_layer3(n: int, seed: int, placeholders: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, object]:
    from syndx.syndx_temp.layer3_rules.rule_engine import RuleBasedExpertSystem
    np.random.seed(seed)
    gen = RuleBasedExpertSystem(random_seed=seed, include_placeholder_rules=placeholders)
    raw = gen.generate_samples(n)
    canon = _canon_from_l23(raw, "L3")
    keep = raw["diagnosis"].astype(str).ne("unknown").to_numpy()
    return canon.loc[keep].reset_index(drop=True), raw, gen


def build_layers(n: int, seed: int, l1_mode: str = "diversity", legacy_l1: bool = False) -> Dict:
    l1 = build_layer1_legacy(n, seed) if legacy_l1 else build_layer1_v2(int(round(L12_OVERSAMPLE * n)), seed, l1_mode)
    l2, raw2 = build_layer2(int(round(L12_OVERSAMPLE * n)), seed)
    l3, raw3, gen3 = build_layer3(int(round(L3_OVERSAMPLE * n)), seed)
    return {"L1": l1, "L2": l2, "L3": l3,
            "meta": {"l3_unknown_fraction": float((raw3["diagnosis"] == "unknown").mean()),
                     "l3_n_rules": len(gen3.rules)}}


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------
def pool(layers: List[pd.DataFrame], weights, total: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = np.asarray(weights, float)
    w = w / w.sum()
    quotas = np.floor(w * total).astype(int)
    quotas[np.argmax(w)] += total - quotas.sum()
    parts = []
    for df, q in zip(layers, quotas):
        if q <= 0:
            continue
        df = df.drop_duplicates(subset=CANON_COLS)
        if q > len(df):
            raise ValueError(f"quota {q} exceeds {len(df)} unique records; generate more")
        idx = rng.choice(len(df), size=q, replace=False)
        parts.append(df.iloc[idx])
    # exact duplicates across layers are removed too (the cohort may then be smaller)
    out = pd.concat(parts, ignore_index=True).drop_duplicates(subset=CANON_COLS, ignore_index=True)
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


def concatenate(layers: List[pd.DataFrame], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = pd.concat(layers, ignore_index=True)
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


def conformance(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    chk = cv.check_records(df)
    rep = {
        "n": int(len(df)),
        "admissible_rate": float(chk["admissible"].mean()),
        "per_layer": {k: float(v) for k, v in chk["admissible"].groupby(df["layer"]).mean().items()},
        "per_constraint_violation_rate": {c: float(1 - chk[c].mean()) for c in chk.columns
                                          if c not in ("admissible", "neuro_recorded")},
        "per_diagnosis": {k: float(v) for k, v in chk["admissible"].groupby(df["diagnosis"]).mean().items()},
        "neuro_recorded_rate": float(chk["neuro_recorded"].mean()),
    }
    return chk, rep


def final_cohort(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    chk, rep = conformance(df)
    return df.loc[chk["admissible"].to_numpy()].reset_index(drop=True), rep


# ---------------------------------------------------------------------------
# Features, grouping, metrics
# ---------------------------------------------------------------------------
def featurize(df: pd.DataFrame) -> np.ndarray:
    t, trg, nys = df["timing"], df["trigger"], df["nystagmus"]
    X = pd.DataFrame({
        "age": df["age"].astype(float),
        "sex_female": df["sex_female"].astype(float),
        "timing_acute": (t == "acute").astype(float),
        "timing_episodic": (t == "episodic").astype(float),
        "timing_chronic": (t == "chronic").astype(float),
        "trig_spontaneous": (trg == "spontaneous").astype(float),
        "trig_positional": (trg == "positional").astype(float),
        "trig_head_movement": (trg == "head_movement").astype(float),
        "trig_other": (~trg.isin(["spontaneous", "positional", "head_movement"])).astype(float),
        "log_duration": np.log10(df["duration_h"].astype(float).clip(lower=1e-4)),
        "hearing": df["hearing"].astype(float),
        "hit_abnormal": df["hit_abnormal"].astype(float),
        "nys_none": (nys == "none").astype(float),
        "nys_peripheral": (nys == "peripheral").astype(float),
        "nys_central": (nys == "central").astype(float),
        "nys_positional": (nys == "positional").astype(float),
        "skew": df["skew"].astype(float),
        "dix_positive": df["dix_positive"].astype(float),
        "htn": df["htn"].astype(float),
        "cvd": df["cvd"].astype(float),
        "migraine": df["migraine"].astype(float),
    })
    return X[FEATURES].to_numpy(float)


def group_keys(df: pd.DataFrame) -> np.ndarray:
    """Discretised clinical signature: records sharing it are kept on one side of a split."""
    age_b = pd.cut(df["age"], cv.AGE_EDGES, right=False, labels=False).astype(str)
    dur_b = pd.cut(df["duration_h"], cv.DURATION_EDGES_H, right=False, labels=False).astype(str)
    cols = [df[c].astype(str) for c in ["diagnosis", "timing", "trigger", "hit_abnormal", "nystagmus",
                                         "skew", "dix_positive", "hearing", "htn", "cvd", "migraine"]]
    key = age_b + "|" + dur_b
    for c in cols:
        key = key + "|" + c
    return key.to_numpy()


def split(df: pd.DataFrame, seed: int, grouped: bool, test_size: float = 0.3):
    y = df["diagnosis"].to_numpy()
    if grouped:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr, te = next(gss.split(df, y, groups=group_keys(df)))
    else:
        tr, te = train_test_split(np.arange(len(df)), test_size=test_size, random_state=seed,
                                  stratify=y)
    return tr, te


def make_model(name: str, seed: int):
    if name == "xgboost":
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.9,
                             colsample_bytree=0.9, random_state=seed, n_jobs=4,
                             eval_metric="mlogloss", tree_method="hist")
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    raise ValueError(name)


def evaluate(df: pd.DataFrame, seed: int, grouped: bool = True, model: str = "xgboost",
             return_model: bool = False) -> Dict:
    counts = df["diagnosis"].value_counts()
    keep = counts[counts >= CLASS_MIN].index
    d = df[df["diagnosis"].isin(keep)].reset_index(drop=True)
    tr, te = split(d, seed, grouped)
    classes = sorted(d["diagnosis"].unique())
    cidx = {c: i for i, c in enumerate(classes)}
    X, y = featurize(d), d["diagnosis"].map(cidx).to_numpy()
    # classes absent from the training fold cannot be learned; drop them from both folds
    present = np.unique(y[tr])
    tr = tr[np.isin(y[tr], present)]
    te = te[np.isin(y[te], present)]
    remap = {old: new for new, old in enumerate(present)}
    yt, ye = np.vectorize(remap.get)(y[tr]), np.vectorize(remap.get)(y[te])
    names = [classes[i] for i in present]
    m = make_model(model, seed)
    m.fit(X[tr], yt)
    proba = m.predict_proba(X[te])
    if proba.shape[1] < len(names):
        full = np.zeros((len(te), len(names)))
        full[:, m.classes_] = proba
        proba = full
    pred = proba.argmax(1)
    labels = list(range(len(names)))
    p, r, f, s = precision_recall_fscore_support(ye, pred, labels=labels, zero_division=0)
    try:
        auc = roc_auc_score(ye, proba, multi_class="ovr", average="macro", labels=labels)
    except ValueError:
        auc = float("nan")
    out = {
        "n_train": int(len(tr)), "n_test": int(len(te)), "classes": names,
        "macro_f1": float(f1_score(ye, pred, average="macro", labels=labels, zero_division=0)),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
        "balanced_accuracy": float(balanced_accuracy_score(ye, pred)),
        "accuracy": float(accuracy_score(ye, pred)), "roc_auc_macro_ovr": float(auc),
        "per_class": {n: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "support": int(s[i])} for i, n in enumerate(names)},
        "confusion_matrix": confusion_matrix(ye, pred, labels=labels).tolist(),
    }
    if return_model:
        out["_model"], out["_names"] = m, names
        out["_test_index"] = te
        out["_frame"] = d
    return out


# ---------------------------------------------------------------------------
# Fidelity (against a stated reference) and coverage
# ---------------------------------------------------------------------------
def _hist(x, bins):
    h, _ = np.histogram(x, bins=bins)
    h = h.astype(float) + 1e-6
    return h / h.sum()


def fidelity(ref: pd.DataFrame, syn: pd.DataFrame) -> Dict:
    R, S = featurize(ref), featurize(syn)
    kl, js, wd = [], [], []
    for j, name in enumerate(FEATURES):
        r, s = R[:, j], S[:, j]
        if name in ("age", "log_duration"):
            bins = np.histogram_bin_edges(np.concatenate([r, s]), bins=20)
        else:
            bins = np.array([-0.5, 0.5, 1.5])
        pr, ps = _hist(r, bins), _hist(s, bins)
        m = 0.5 * (pr + ps)
        kl.append(float(np.sum(pr * np.log(pr / ps))))
        js.append(float(0.5 * np.sum(pr * np.log(pr / m)) + 0.5 * np.sum(ps * np.log(ps / m))))
        scale = np.std(r) if np.std(r) > 0 else 1.0
        wd.append(float(wasserstein_distance(r / scale, s / scale)))
    return {"mean_kl": float(np.mean(kl)), "mean_js": float(np.mean(js)),
            "mean_wasserstein_std": float(np.mean(wd)), "n_features": len(FEATURES)}


def coverage(df: pd.DataFrame, min_count: int = 30) -> Dict:
    c = df["diagnosis"].value_counts()
    p = c / c.sum()
    ent = float(-(p * np.log(p)).sum() / np.log(len(cv.DIAGNOSES)))
    return {"n_classes_present": int((c > 0).sum()),
            "n_classes_ge_min": int((c >= min_count).sum()),
            "normalised_entropy": ent,
            "min_class_count": int(c.reindex(cv.DIAGNOSES).fillna(0).min())}


def ci95(values) -> Dict:
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return {"mean": float("nan"), "sd": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "n": 0}
    from scipy.stats import t
    m, sd = v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0
    h = t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return {"mean": float(m), "sd": float(sd), "ci_low": float(m - h), "ci_high": float(m + h),
            "n": int(len(v))}
