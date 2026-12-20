"""
Diagnostic-criteria constraint set, version 2 (SciRep revision, 2026-12).

Each constraint is derived from a published diagnostic criterion where one
exists; constraints without a published source are labelled as such in
RULE_PROVENANCE. None of these constraints has been confirmed by clinicians
in this study.

One validator (`check_records`) is used everywhere: for the enumeration of
the discretised space, for Layer-1 sampling, and for the post-fusion
conformance check of the merged cohort. A record is "admissible" when its
diagnosis label satisfies the diagnosis-specific constraints and the global
timing/duration constraints.

Canonical record columns (all layers are projected onto these):
    timing        acute | episodic | chronic
    trigger       spontaneous | positional | head_movement | valsalva |
                  auditory | visual | orthostatic | other
    diagnosis     one of DIAGNOSES
    hit_abnormal  bool   head impulse test shows a corrective saccade
    nystagmus     none | peripheral | central | positional
    skew          bool   skew deviation present
    dix_positive  bool   Dix-Hallpike positive
    neuro         bool   focal neurological signs (NaN = not recorded)
    age           years
    htn, cvd      bool   hypertension; cardiovascular disease / AF
    hearing       bool   hearing loss or tinnitus
    migraine      bool   history of migraine
    duration_h    episode / symptom duration in hours
    sbp           systolic blood pressure, mmHg (NaN = not recorded)
"""

from typing import Dict, List

import numpy as np
import pandas as pd

DIAGNOSES: List[str] = [
    "stroke",
    "tia",
    "ms",
    "bppv_pc",
    "vestibular_neuritis",
    "labyrinthitis",
    "menieres",
    "vestibular_migraine",
    "pppd",
    "orthostatic_hod",
    "cardiovascular",
    "medication_induced",
    "cervicogenic",
    "other",
]

TIMINGS = ["acute", "episodic", "chronic"]
TRIGGERS = ["spontaneous", "positional", "head_movement", "valsalva",
            "auditory", "visual", "orthostatic"]
NYSTAGMUS = ["none", "peripheral", "central", "positional"]

# Duration bands (hours); edges chosen at the thresholds used by the criteria.
DURATION_EDGES_H = [0.0, 1 / 60, 5 / 60, 20 / 60, 12.0, 24.0, 72.0, np.inf]
DURATION_LABELS = ["<1 min", "1-5 min", "5-20 min", "20 min-12 h",
                   "12-24 h", "24-72 h", ">72 h"]
DURATION_REP_H = [0.5 / 60, 3 / 60, 10 / 60, 2.0, 18.0, 48.0, 2160.0]
AGE_EDGES = [18, 50, 61, 101]
AGE_LABELS = ["18-49", "50-60", "61-100"]
AGE_REP = [35, 55, 75]
SBP_LABELS = ["<=120", ">120"]
SBP_REP = [100, 140]

# Mapping of every raw label emitted by any generator onto the canonical taxonomy.
# "unknown" (no rule fired) is not a diagnosis: such records are excluded upstream.
RAW_TO_CANONICAL: Dict[str, str] = {
    # phase-1 / legacy 16-class labels
    "cerebellar_stroke": "stroke",
    "transient_ischemic_attack": "tia",
    "multiple_sclerosis": "ms",
    "benign_paroxysmal_positional_vertigo": "bppv_pc",
    "vestibular_neuritis": "vestibular_neuritis",
    "labyrinthitis": "labyrinthitis",
    "menieres_disease": "menieres",
    "vestibular_migraine": "vestibular_migraine",
    "migraine_associated_vertigo": "vestibular_migraine",  # merged (same entity)
    "orthostatic_hypotension": "orthostatic_hod",
    "cardiovascular": "cardiovascular",
    "psychiatric": "other",
    "medication_induced": "medication_induced",
    "cervicogenic": "cervicogenic",
    "other": "other",
    "undetermined": "other",  # merged with residual class
    # Layer-2 / Layer-3 labels
    "posterior_circulation_stroke": "stroke",
    "stroke": "stroke",
    "tia": "tia",
    "ms": "ms",
    "bppv_posterior_canal": "bppv_pc",
    "BPPV_posterior_canal": "bppv_pc",
    "bppv_pc": "bppv_pc",
    "menieres": "menieres",
    "pppd": "pppd",
    "orthostatic_hod": "orthostatic_hod",
    "medication_induced": "medication_induced",
    "cervicogenic_dizziness": "cervicogenic",
    "benign_positional_dizziness": "other",  # not confirmed as BPPV
    "anxiety_related_dizziness": "other",
    "high_risk_screen": "other",
}


def to_canonical(raw: str) -> str:
    return RAW_TO_CANONICAL.get(str(raw), "other")


# ---------------------------------------------------------------------------
# Provenance: one row per constraint. "source_type" is one of
#   published-criterion | published-criterion (simplified) | proxy | none
# ---------------------------------------------------------------------------
RULE_PROVENANCE: List[Dict[str, str]] = [
    {"id": "G1", "applies_to": "all", "rule": "acute -> duration >= 24 h",
     "source": "Newman-Toker & Edlow 2015 (TiTrATE); Bisdorff et al. 2009 (ICVD classification)",
     "clause": "acute vestibular syndrome: continuous symptoms lasting days",
     "source_type": "published-criterion (simplified)"},
    {"id": "G2", "applies_to": "all", "rule": "episodic -> duration <= 24 h",
     "source": "Newman-Toker & Edlow 2015 (TiTrATE)",
     "clause": "episodic vestibular syndrome: episodes of seconds to hours",
     "source_type": "published-criterion (simplified)"},
    {"id": "G3", "applies_to": "all", "rule": "chronic -> duration > 72 h (persistent)",
     "source": "Bisdorff et al. 2009 (ICVD); Staab et al. 2017",
     "clause": "chronic vestibular syndrome: symptoms lasting months",
     "source_type": "published-criterion (simplified)"},
    {"id": "S1", "applies_to": "stroke",
     "rule": "acute AND spontaneous AND nystagmus present AND (HIT normal OR central nystagmus OR skew)",
     "source": "Kattah et al. 2009 (HINTS)",
     "clause": "in AVS with nystagmus, any of normal HIT, direction-changing nystagmus, skew deviation indicates a central cause",
     "source_type": "published-criterion"},
    {"id": "T1", "applies_to": "tia",
     "rule": "episodic AND spontaneous AND (age >= 50 OR hypertension OR CVD)",
     "source": "none (no published diagnostic criterion for isolated vestibular TIA)",
     "clause": "-", "source_type": "none"},
    {"id": "M1", "applies_to": "ms", "rule": "age < 61 AND (focal signs OR central nystagmus)",
     "source": "Thompson et al. 2018 (McDonald 2017) for MS itself",
     "clause": "clinical attack with objective brainstem/cerebellar evidence",
     "source_type": "proxy"},
    {"id": "B1", "applies_to": "bppv_pc",
     "rule": "episodic AND positional AND duration < 1 min AND Dix-Hallpike positive AND positional nystagmus AND no focal signs",
     "source": "von Brevern et al. 2015 (Barany BPPV criteria, posterior canal canalolithiasis)",
     "clause": "A recurrent positional attacks; B duration < 1 min; C positional upbeat-torsional nystagmus on Dix-Hallpike; D not better accounted for",
     "source_type": "published-criterion"},
    {"id": "N1", "applies_to": "vestibular_neuritis",
     "rule": "acute AND HIT abnormal AND peripheral nystagmus AND no skew AND no focal signs AND no hearing symptoms",
     "source": "Strupp et al. 2022 (Barany criteria, acute unilateral vestibulopathy)",
     "clause": "A acute vertigo >= 24 h; B spontaneous peripheral nystagmus; C unambiguous HIT deficit; D no acute central, audiological signs",
     "source_type": "published-criterion"},
    {"id": "L1", "applies_to": "labyrinthitis",
     "rule": "N1 pattern with hearing symptoms present",
     "source": "Strupp et al. 2022 (exclusion D) used inversely",
     "clause": "AUVP with audiological signs is excluded from vestibular neuritis",
     "source_type": "proxy"},
    {"id": "D1", "applies_to": "menieres",
     "rule": "episodic AND hearing symptoms AND 20 min <= duration <= 12 h",
     "source": "Lopez-Escamez et al. 2015 (Barany Meniere's disease criteria)",
     "clause": "definite MD: >= 2 spontaneous episodes 20 min-12 h; SNHL; fluctuating aural symptoms",
     "source_type": "published-criterion (simplified)"},
    {"id": "V1", "applies_to": "vestibular_migraine",
     "rule": "episodic AND 5 min <= duration <= 24 h AND migraine history AND no focal signs AND no skew",
     "source": "Lempert et al. 2012; Lempert et al. 2022 (Barany/ICHD vestibular migraine criteria)",
     "clause": "A >= 5 episodes 5 min-72 h; B migraine history; D not better accounted for",
     "source_type": "published-criterion (simplified)"},
    {"id": "P1", "applies_to": "pppd",
     "rule": "chronic AND trigger in {visual, head movement, orthostatic} AND normal bedside examination",
     "source": "Staab et al. 2017 (Barany PPPD criteria)",
     "clause": "A persistent >= 3 months; B exacerbated by upright posture, motion, visual stimuli",
     "source_type": "published-criterion (simplified)"},
    {"id": "O1", "applies_to": "orthostatic_hod",
     "rule": "orthostatic trigger AND SBP <= 120",
     "source": "Kim et al. 2019 (Barany hemodynamic orthostatic dizziness)",
     "clause": "symptoms on standing (criterion); resting SBP is a proxy for the postural drop",
     "source_type": "proxy"},
    {"id": "C1", "applies_to": "cardiovascular", "rule": "hypertension OR CVD OR age > 60",
     "source": "none", "clause": "-", "source_type": "none"},
    {"id": "R1", "applies_to": "medication_induced",
     "rule": "HIT normal AND nystagmus in {none, central} AND Dix-Hallpike negative",
     "source": "none", "clause": "-", "source_type": "none"},
    {"id": "K1", "applies_to": "cervicogenic",
     "rule": "head-movement trigger AND HIT normal AND no focal signs AND Dix-Hallpike negative",
     "source": "none (no accepted consensus criteria; entity debated)", "clause": "-",
     "source_type": "none"},
    {"id": "Z1", "applies_to": "other", "rule": "global constraints only",
     "source": "residual class", "clause": "-", "source_type": "none"},
]


def _b(s: pd.Series) -> np.ndarray:
    return s.fillna(False).astype(bool).to_numpy()


def check_records(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate every constraint on canonical records.

    Returns a DataFrame with one boolean column per constraint id
    (True = satisfied or not applicable) and an 'admissible' column.
    A missing focal-sign value (NaN) is treated as 'not recorded' and does not
    fail a constraint; `neuro_recorded` reports how often that happened.
    """
    t, trg, dx = df["timing"].to_numpy(), df["trigger"].to_numpy(), df["diagnosis"].to_numpy()
    hit, nys = _b(df["hit_abnormal"]), df["nystagmus"].to_numpy()
    skew, dixp = _b(df["skew"]), _b(df["dix_positive"])
    neuro_rec = df["neuro"].notna().to_numpy()
    neuro = _b(df["neuro"])
    age, dur = df["age"].to_numpy(float), df["duration_h"].to_numpy(float)
    htn, cvd, hear, mig = _b(df["htn"]), _b(df["cvd"]), _b(df["hearing"]), _b(df["migraine"])
    sbp = df["sbp"].to_numpy(float)
    sbp_low = np.where(np.isnan(sbp), True, sbp <= 120)  # not recorded -> not evaluable

    acute, epis, chron = t == "acute", t == "episodic", t == "chronic"
    spont = trg == "spontaneous"
    no_neuro = ~neuro  # NaN -> False -> no_neuro True
    normal_exam = ~hit & (nys == "none") & ~skew & ~dixp & no_neuro

    def only(d, cond):
        return ~(dx == d) | cond

    out = {
        "G1": ~acute | (dur >= 24),
        "G2": ~epis | (dur <= 24),
        "G3": ~chron | (dur > 72),
        "S1": only("stroke", acute & spont & (nys != "none") & (~hit | (nys == "central") | skew)),
        "T1": only("tia", epis & spont & ((age >= 50) | htn | cvd)),
        "M1": only("ms", (age < 61) & (neuro | (nys == "central"))),
        "B1": only("bppv_pc", epis & (trg == "positional") & (dur < 1 / 60) & dixp
                   & (nys == "positional") & no_neuro),
        "N1": only("vestibular_neuritis", acute & hit & (nys == "peripheral") & ~skew
                   & no_neuro & ~hear),
        "L1": only("labyrinthitis", acute & hit & (nys == "peripheral") & ~skew
                   & no_neuro & hear),
        "D1": only("menieres", epis & hear & (dur >= 20 / 60) & (dur <= 12)),
        "V1": only("vestibular_migraine", epis & (dur >= 5 / 60) & (dur <= 24) & mig
                   & no_neuro & ~skew),
        "P1": only("pppd", chron & np.isin(trg, ["visual", "head_movement", "orthostatic"])
                   & normal_exam),
        "O1": only("orthostatic_hod", (trg == "orthostatic") & sbp_low),
        "C1": only("cardiovascular", htn | cvd | (age > 60)),
        "R1": only("medication_induced", ~hit & np.isin(nys, ["none", "central"]) & ~dixp),
        "K1": only("cervicogenic", (trg == "head_movement") & ~hit & no_neuro & ~dixp),
    }
    res = pd.DataFrame(out, index=df.index)
    res["admissible"] = res.all(axis=1)
    res["neuro_recorded"] = neuro_rec
    return res


def admissible_diagnoses(df: pd.DataFrame) -> pd.DataFrame:
    """For each record, which canonical diagnoses would be admissible (bool matrix)."""
    cols = {}
    for d in DIAGNOSES:
        tmp = df.copy()
        tmp["diagnosis"] = d
        cols[d] = check_records(tmp)["admissible"].to_numpy()
    return pd.DataFrame(cols, index=df.index)


# ---------------------------------------------------------------------------
# Enumeration of the discretised space
# ---------------------------------------------------------------------------
CELL_DIMS: Dict[str, List] = {
    "timing": TIMINGS,
    "trigger": TRIGGERS,
    "hit_abnormal": [False, True],
    "nystagmus": NYSTAGMUS,
    "skew": [False, True],
    "dix_positive": [False, True],
    "neuro": [False, True],
    "age_band": AGE_LABELS,
    "htn": [False, True],
    "cvd": [False, True],
    "hearing": [False, True],
    "migraine": [False, True],
    "duration_band": DURATION_LABELS,
    "sbp_band": SBP_LABELS,
}


def cells_for_diagnosis(dx: str) -> pd.DataFrame:
    """All cells for one diagnosis, as canonical records with representative values."""
    sizes = [len(v) for v in CELL_DIMS.values()]
    codes = np.indices(sizes, dtype=np.int8).reshape(len(sizes), -1)
    rec = {}
    for i, (name, values) in enumerate(CELL_DIMS.items()):
        arr = np.asarray(values, dtype=object)[codes[i]]
        rec[name] = arr
    df = pd.DataFrame(rec)
    df["diagnosis"] = dx
    df["age"] = np.asarray(AGE_REP, float)[codes[list(CELL_DIMS).index("age_band")]]
    df["duration_h"] = np.asarray(DURATION_REP_H, float)[codes[list(CELL_DIMS).index("duration_band")]]
    df["sbp"] = np.asarray(SBP_REP, float)[codes[list(CELL_DIMS).index("sbp_band")]]
    for c in ["hit_abnormal", "skew", "dix_positive", "neuro", "htn", "cvd", "hearing", "migraine"]:
        df[c] = df[c].astype(bool)
    return df


def total_cells() -> int:
    n = len(DIAGNOSES)
    for v in CELL_DIMS.values():
        n *= len(v)
    return n


def enumerate_valid_cells() -> pd.DataFrame:
    parts = []
    for dx in DIAGNOSES:
        cells = cells_for_diagnosis(dx)
        ok = check_records(cells)["admissible"].to_numpy()
        parts.append(cells.loc[ok].drop(columns=["age", "duration_h", "sbp"]))
    return pd.concat(parts, ignore_index=True)


def provenance_table() -> pd.DataFrame:
    return pd.DataFrame(RULE_PROVENANCE)
