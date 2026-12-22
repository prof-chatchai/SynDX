"""Lightweight regression tests for the constraint base (no model training)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from syndx.phase1_knowledge import criteria_v2 as cv  # noqa: E402


def record(**kw):
    base = dict(timing="episodic", trigger="spontaneous", diagnosis="other", hit_abnormal=False,
                nystagmus="none", skew=False, dix_positive=False, neuro=False, age=40.0, htn=False,
                cvd=False, hearing=False, migraine=False, duration_h=2.0, sbp=110.0)
    base.update(kw)
    df = pd.DataFrame([base])
    df["neuro"] = df["neuro"].astype(object)
    return df


def ok(**kw):
    return bool(cv.check_records(record(**kw))["admissible"].iloc[0])


def test_seventeen_rules_documented():
    assert len(cv.RULE_PROVENANCE) == 17


def test_menieres_duration_window():
    assert ok(diagnosis="menieres", hearing=True, duration_h=2.0)
    assert not ok(diagnosis="menieres", hearing=True, duration_h=0.05)
    assert not ok(diagnosis="menieres", hearing=False, duration_h=2.0)


def test_stroke_needs_central_sign():
    base = dict(diagnosis="stroke", timing="acute", duration_h=48.0, nystagmus="peripheral")
    assert not ok(hit_abnormal=True, **base)
    assert ok(hit_abnormal=False, **base)


def test_neuritis_labyrinthitis_exclusive_on_hearing():
    kw = dict(timing="acute", duration_h=48.0, hit_abnormal=True, nystagmus="peripheral")
    assert ok(diagnosis="vestibular_neuritis", hearing=False, **kw)
    assert not ok(diagnosis="vestibular_neuritis", hearing=True, **kw)
    assert ok(diagnosis="labyrinthitis", hearing=True, **kw)


def test_enumeration_counts_match_committed_result():
    committed = json.loads((ROOT / "results" / "revision_noresample" / "enumeration_v2.json").read_text())
    assert cv.total_cells() == committed["total_cells"]
    per_dx = {}
    for dx in cv.DIAGNOSES[:0] or ["bppv_pc", "pppd", "stroke"]:
        cells = cv.cells_for_diagnosis(dx)
        per_dx[dx] = int(cv.check_records(cells)["admissible"].sum())
    assert per_dx == {k: committed["valid_cells_per_diagnosis"][k] for k in per_dx}


def test_committed_results_match_manuscript_values():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "revision" / "verify_results.py")],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:]


def test_manifest_matches_committed_results():
    if not (ROOT / "results" / "SHA256SUMS").exists():
        pytest.skip("manifest not yet generated")
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "revision" / "make_manifest.py"), "--check"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:]


def test_z3_encoding_agrees_with_validator_on_random_records():
    z3 = pytest.importorskip("z3")  # noqa: F841
    sys.path.insert(0, str(ROOT / "scripts" / "revision"))
    import sat_analysis as sa
    rr = sa.random_records(3000, 7)
    truth = cv.check_records(rr)["admissible"].to_numpy()
    env = sa.env_from(rr)
    enc = np.zeros(len(rr), bool)
    for dx in cv.DIAGNOSES:
        m = rr["diagnosis"].to_numpy() == dx
        enc[m] = sa.evaluate(sa.formula(dx), env, len(rr))[m]
    assert (truth == enc).all()
