"""
Exhaustive enumeration of the discretised TiTrATE configuration space.

Why this module exists (SciRep revision, 2026-12):
    Earlier versions of the paper described Layer 1 as an exhaustive
    enumeration yielding "~8,400" archetypes. No code computed that number:
    `TiTrATEFormalizer.get_expected_archetype_count()` returns a literal 8400,
    and `ArchetypeGenerator.generate_archetypes()` is rejection sampling.
    This module replaces that claim with an actual enumeration.

Design:
    Every variable read by `TiTrATEFormalizer.check_constraints` is represented
    as a discrete dimension. Continuous variables are binned at exactly the
    thresholds the constraints use, so the validity of a cell does not depend
    on where inside a bin a value falls:
        age            : [18,49] | [50,60] | [61,100]   (thresholds 50, >60)
        duration (h)   : <0.5 | [0.5,24) | >24           (thresholds 0.5, 24)
        systolic BP    : <=120 | >120                    (threshold 120)
    Urgency is not a free dimension: it is derived from diagnosis and
    neurological signs with the same rule the generator uses
    (`ArchetypeGenerator._determine_urgency`).

    The constraint function is re-expressed in vectorised form and is checked
    against the original object-level `check_constraints` by
    `cross_check()` on randomly drawn cells (see scripts/enumerate_titrate_space.py).
"""

from itertools import product
from typing import Dict, List

import numpy as np
import pandas as pd

from .titrate_formalizer import (
    ClinicalArchetype,
    DiagnosisCategory,
    ExaminationFindings,
    TimingPattern,
    TriggerType,
)

TIMING = list(TimingPattern)
TRIGGER = list(TriggerType)
DIAGNOSIS = list(DiagnosisCategory)
HIT = ["normal", "abnormal_peripheral", "abnormal_central"]
NYSTAGMUS = ["none", "peripheral", "central", "positional"]
SKEW = [False, True]
DIX_HALLPIKE = ["negative", "positive_right", "positive_left"]
NEURO = [False, True]
AGE_BAND = ["18-49", "50-60", "61-100"]
HTN = [False, True]
CVD = [False, True]
HEARING = [False, True]  # hearing loss or tinnitus present
DURATION_BAND = ["<0.5h", "0.5-24h", ">24h"]
SBP_BAND = ["<=120", ">120"]

# Order matters: it fixes the column order of the enumeration grid.
DIMENSIONS: Dict[str, List] = {
    "timing": TIMING,
    "trigger": TRIGGER,
    "diagnosis": DIAGNOSIS,
    "hit": HIT,
    "nystagmus": NYSTAGMUS,
    "skew": SKEW,
    "dix_hallpike": DIX_HALLPIKE,
    "neuro": NEURO,
    "age_band": AGE_BAND,
    "htn": HTN,
    "cvd": CVD,
    "hearing": HEARING,
    "duration_band": DURATION_BAND,
    "sbp_band": SBP_BAND,
}

# Representative in-bin values used only to instantiate objects for cross-checking.
AGE_REP = [35, 55, 75]
DURATION_REP = [0.1, 4.0, 72.0]
SBP_REP = [100, 140]


def _idx(values: List, member) -> int:
    return values.index(member)


def total_cells() -> int:
    n = 1
    for v in DIMENSIONS.values():
        n *= len(v)
    return n


def _grid() -> Dict[str, np.ndarray]:
    sizes = [len(v) for v in DIMENSIONS.values()]
    codes = np.indices(sizes, dtype=np.int8).reshape(len(sizes), -1)
    return {name: codes[i] for i, name in enumerate(DIMENSIONS)}


def derived_urgency(diagnosis: np.ndarray, neuro: np.ndarray) -> np.ndarray:
    """Same rule as ArchetypeGenerator._determine_urgency."""
    stroke_tia = np.isin(
        diagnosis,
        [_idx(DIAGNOSIS, DiagnosisCategory.STROKE), _idx(DIAGNOSIS, DiagnosisCategory.TIA)],
    )
    ms = diagnosis == _idx(DIAGNOSIS, DiagnosisCategory.MS)
    return np.where(stroke_tia, 2, np.where(ms | (neuro == 1), 1, 0)).astype(np.int8)


def validity_mask(g: Dict[str, np.ndarray]) -> np.ndarray:
    """Vectorised mirror of TiTrATEFormalizer.check_constraints (constraints 1-10)."""
    D = lambda d: g["diagnosis"] == _idx(DIAGNOSIS, d)  # noqa: E731
    acute = g["timing"] == _idx(TIMING, TimingPattern.ACUTE)
    episodic = g["timing"] == _idx(TIMING, TimingPattern.EPISODIC)
    urgency = derived_urgency(g["diagnosis"], g["neuro"])
    ok = np.ones(g["timing"].shape[0], dtype=bool)

    # C1 stroke
    stroke_bad = (
        ~acute
        | ((g["age_band"] == 0) & (g["cvd"] == 0))
        | ((g["hit"] != 0) & (g["nystagmus"] == _idx(NYSTAGMUS, "peripheral")))
        | (urgency != 2)
    )
    ok &= ~(D(DiagnosisCategory.STROKE) & stroke_bad)

    # C2 BPPV
    bppv_bad = (
        ~episodic
        | (g["trigger"] != _idx(TRIGGER, TriggerType.POSITIONAL))
        | (g["dix_hallpike"] == 0)
        | (g["neuro"] == 1)
    )
    ok &= ~(D(DiagnosisCategory.BPPV) & bppv_bad)

    # C3 vestibular neuritis
    vn_bad = (
        ~acute
        | (g["hit"] == 0)
        | (g["nystagmus"] != _idx(NYSTAGMUS, "peripheral"))
        | (g["skew"] == 1)
    )
    ok &= ~(D(DiagnosisCategory.VESTIBULAR_NEURITIS) & vn_bad)

    # C4 Meniere's
    men_bad = ~episodic | (g["hearing"] == 0) | (g["duration_band"] == 0)
    ok &= ~(D(DiagnosisCategory.MENIERES) & men_bad)

    # C5 orthostatic hypotension
    oh_bad = (g["trigger"] != _idx(TRIGGER, TriggerType.ORTHOSTATIC)) | (g["sbp_band"] == 1)
    ok &= ~(D(DiagnosisCategory.ORTHOSTATIC) & oh_bad)

    # C6, C7: satisfied by construction (age bins within 18-100; representative vitals in range)

    # C8 duration vs timing
    ok &= ~(acute & (g["duration_band"] != 2))
    ok &= ~(episodic & (g["duration_band"] == 2))

    # C9 cardiovascular diagnosis needs a risk factor
    cv_bad = (g["htn"] == 0) & (g["cvd"] == 0) & (g["age_band"] != 2)
    ok &= ~(D(DiagnosisCategory.CARDIOVASCULAR) & cv_bad)

    # C10 central diagnoses urgent or emergency
    central = D(DiagnosisCategory.STROKE) | D(DiagnosisCategory.TIA) | D(DiagnosisCategory.MS)
    ok &= ~(central & (urgency < 1))
    return ok


def enumerate_space() -> pd.DataFrame:
    """Return every valid cell as integer codes (one column per dimension) plus urgency."""
    g = _grid()
    mask = validity_mask(g)
    df = pd.DataFrame({k: v[mask] for k, v in g.items()})
    df["urgency"] = derived_urgency(df["diagnosis"].to_numpy(), df["neuro"].to_numpy())
    return df.reset_index(drop=True)


def decode(df: pd.DataFrame) -> pd.DataFrame:
    """Integer codes -> readable labels."""
    out = df.copy()
    for name, values in DIMENSIONS.items():
        labels = [getattr(v, "value", v) for v in values]
        out[name] = [labels[i] for i in df[name]]
    return out


def cell_to_archetype(cell: Dict[str, int]) -> ClinicalArchetype:
    """Instantiate a cell with representative in-bin values (features are a placeholder)."""
    sbp = SBP_REP[cell["sbp_band"]]
    exam = ExaminationFindings(
        head_impulse_test=HIT[cell["hit"]],
        nystagmus_type=NYSTAGMUS[cell["nystagmus"]],
        test_of_skew=SKEW[cell["skew"]],
        dix_hallpike_result=DIX_HALLPIKE[cell["dix_hallpike"]],
        romberg_test="normal",
        gait_assessment="normal",
        neurological_signs=NEURO[cell["neuro"]],
        blood_pressure_systolic=sbp,
        blood_pressure_diastolic=int(sbp * 0.6),
        heart_rate=75,
    )
    dx = DIAGNOSIS[cell["diagnosis"]]
    urgency = int(derived_urgency(np.array([cell["diagnosis"]]), np.array([cell["neuro"]]))[0])
    return ClinicalArchetype(
        timing=TIMING[cell["timing"]],
        trigger=TRIGGER[cell["trigger"]],
        examination=exam,
        diagnosis=dx,
        features=np.zeros(150),
        urgency=urgency,
        age=AGE_REP[cell["age_band"]],
        gender="F",
        has_hypertension=HTN[cell["htn"]],
        has_diabetes=False,
        has_cardiovascular_disease=CVD[cell["cvd"]],
        has_migraine_history=False,
        symptom_duration_hours=DURATION_REP[cell["duration_band"]],
        symptom_severity=5,
        nausea_vomiting=False,
        headache=False,
        hearing_loss=HEARING[cell["hearing"]],
        tinnitus=False,
    )


def cross_check(n: int = 20000, seed: int = 42) -> Dict[str, int]:
    """Compare vectorised validity with the original check_constraints on random cells."""
    rng = np.random.default_rng(seed)
    sizes = [len(v) for v in DIMENSIONS.values()]
    cells = np.stack([rng.integers(0, s, n) for s in sizes]).astype(np.int8)
    g = {name: cells[i] for i, name in enumerate(DIMENSIONS)}
    fast = validity_mask(g)
    slow = np.array(
        [cell_to_archetype({k: int(g[k][j]) for k in g}).is_valid() for j in range(n)]
    )
    return {
        "n_checked": int(n),
        "n_agree": int((fast == slow).sum()),
        "n_valid_in_sample": int(slow.sum()),
    }
