"""Verify regenerated results against the manuscript values and, optionally, a reference copy.

  python scripts/revision/verify_results.py [--new DIR] [--ref DIR] [--out report.json]

Manuscript check: a value MATCHES if it rounds to the printed number; is WITHIN
tolerance if |new - printed| <= tol; otherwise DIFFERS. Reference check: every
number in every JSON/CSV file of the reference folder (timing and memory fields
listed separately). Exit code 1 if any non-timing value DIFFERS.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TIMING_KEYS = ("t_total", "t_generate", "t_pool", "t_validate", "peak_mb", "baseline_mb",
               "fit_seconds", "loglog", "seconds", "size_bytes")

# (file, key path, printed value, decimals, tolerance)
_M = "summary/"
MANUSCRIPT = [
    ("enumeration_v2", "total_cells", 12644352, 0, 0),
    ("enumeration_v2", "valid_cells", 924704, 0, 0),
    ("enumeration_v2", "valid_timing_trigger_diagnosis_triples", 124, 0, 0),
    ("export", "n", 9448, 0, 0),
    ("export", "class_counts/tia", 1841, 0, 0),
    ("export", "class_counts/cardiovascular", 130, 0, 0),
    ("main", _M + "xgboost|grouped/macro_f1/mean", .754, 3, .005),
    ("main", _M + "xgboost|grouped/roc_auc_macro_ovr/mean", .980, 3, .003),
    ("main", _M + "xgboost|grouped/accuracy/mean", .844, 3, .005),
    ("main", _M + "xgboost|random/macro_f1/mean", .768, 3, .005),
    ("main", _M + "logistic|grouped/macro_f1/mean", .749, 3, .005),
    ("main", _M + "logistic|random/macro_f1/mean", .747, 3, .005),
    ("main", _M + "majority|grouped/macro_f1/mean", .024, 3, .002),
    ("main", _M + "cohort/conformance_pre_filter/mean", .945, 3, .002),
    ("main", _M + "cohort/fid_mean_kl/mean", .085, 3, .002),
    ("main", _M + "cohort/fid_mean_js/mean", .019, 3, .001),
    ("main", _M + "cohort/fid_mean_wasserstein_std/mean", .263, 3, .005),
    ("review_checks", "summary/n_final/mean", 9448.4, 1, 1),
    ("review_checks", "summary/n_signatures/mean", 4590.7, 0, 5),
    ("review_checks", "per_class_f1_mean/cardiovascular", .119, 3, .02),
    ("review_checks", "per_class_f1_mean/orthostatic_hod", .294, 3, .02),
    ("review_checks", "per_class_f1_mean/medication_induced", .432, 3, .02),
    ("review_checks", "per_class_f1_mean/bppv_pc", .995, 3, .005),
    ("ablation", "fusion/L1_only/macro_f1/mean", .670, 3, .005),
    ("ablation", "fusion/L3_only/macro_f1/mean", .912, 3, .005),
    ("ablation", "fusion/equal_pooling/macro_f1/mean", .723, 3, .005),
    ("ablation", "fusion/selected_pooling_no_filter/macro_f1/mean", .696, 3, .005),
    ("ablation", "diversity/proportional/fused_macro_f1/mean", .706, 3, .005),
    ("rules", "unknown_rate_named", .504, 3, .001),
    ("rules", "records_where_any_placeholder_fired", 0, 0, 0),
    ("cpt", "nominal/l2_admissible_rate", .651, 3, .002),
    ("fhir_validation", "n_valid", 9448, 0, 0),
    # results/strengthening (written by sat_analysis.py, run_strengthening.py, run_second_domain.py)
    ("strengthening/sat_analysis", "equivalence/cell_mismatches", 0, 0, 0),
    ("strengthening/sat_analysis", "equivalence/random_mismatches", 0, 0, 0),
    ("strengthening/sat_analysis", "coverage/admit_a_named_diagnosis", 330320, 0, 0),
    ("strengthening/sat_analysis", "coverage/admit_two_or_more_named", 188558, 0, 0),
    ("strengthening/sat_analysis", "pairwise/n_overlapping", 37, 0, 0),
    ("strengthening/sat_analysis", "mutation/mutants", 259, 0, 0),
    ("strengthening/sat_analysis", "mutation/non_equivalent", 233, 0, 0),
    ("strengthening/sat_analysis", "mutation/killed_by_12_tests", 99, 0, 0),
    ("strengthening/sat_analysis", "mutation/killed_by_cohort_check", 86, 0, 0),
    ("strengthening/sat_analysis", "mutation/killed_by_tests_or_cohort_check", 134, 0, 0),
    ("strengthening/feature_ablation", "summary/selected_pool|without_hearing/macro_f1/mean", .645, 3, .005),
    ("strengthening/feature_ablation", "summary/selected_pool|plus_sbp_neuro/macro_f1/mean", .807, 3, .005),
    ("strengthening/feature_ablation", "summary/selected_pool|plus_missingness_only/macro_f1/mean", .781, 3, .005),
    ("strengthening/feature_ablation", "summary/layer1_only|plus_sbp_neuro/macro_f1/mean", .729, 3, .005),
    ("strengthening/fair_baselines", "summary/TVAE|validator filter/macro_f1/mean", .693, 3, .01),
    ("strengthening/fair_baselines", "summary/CTGAN|unfiltered/acceptance/mean", .543, 3, .01),
    ("strengthening/second_domain", "classifier/macro_f1_mean", .968, 3, .005),
    ("strengthening/second_domain", "vectors_admitting_two_or_more", 72, 0, 0),
]


def flat(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flat(v, f"{prefix}/{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flat(v, f"{prefix}/{i}" if prefix else str(i))
    else:
        yield prefix, obj


def lookup(obj, path):
    for k in path.split("/"):
        obj = obj[k]
    return obj


def classify(new, ref, tol):
    if isinstance(ref, (bool, str)) or ref is None or isinstance(new, (bool, str)) or new is None:
        return "exact" if new == ref else "differ"
    if new == ref or (np.isnan(new) and np.isnan(ref)) or abs(new - ref) <= 1e-9:
        return "exact"
    return "within" if abs(new - ref) <= tol else "differ"


def load(path):
    if path.suffix == ".json":
        return dict(flat(json.loads(path.read_text(encoding="utf-8"))))
    return dict(flat(pd.read_csv(path).to_dict("list")))


def check_manuscript(new_dir):
    rows = []
    for name, key, printed, dec, tol in MANUSCRIPT:
        try:
            base = new_dir.parent if name.startswith("strengthening/") else new_dir
            v = lookup(json.loads((base / f"{name}.json").read_text(encoding="utf-8")), key)
        except (FileNotFoundError, KeyError):
            rows.append({"file": name, "key": key, "printed": printed, "new": None, "status": "differ"})
            continue
        status = "exact" if round(float(v), dec) == round(float(printed), dec) else (
            "within" if abs(v - printed) <= tol else "differ")
        rows.append({"file": name, "key": key, "printed": printed, "new": v, "status": status})
    return rows


def check_reference(new_dir, ref_dir, tol=0.005):
    rows = []
    files = sorted(p for p in ref_dir.iterdir() if p.suffix in (".json", ".csv"))
    for ref_path in files:
        if ref_path.name == "fhir_example_bundle.json":
            continue
        new_path = new_dir / ref_path.name
        if not new_path.exists():
            rows.append({"file": ref_path.name, "exact": 0, "within": 0, "differ": 1, "timing": 0,
                         "examples": ["file not regenerated"]})
            continue
        ref, new = load(ref_path), load(new_path)
        c = {"file": ref_path.name, "exact": 0, "within": 0, "differ": 0, "timing": 0, "examples": []}
        for key, value in ref.items():
            if any(t in key for t in TIMING_KEYS) or ref_path.name.startswith("scalability") and "n_final" not in key:
                c["timing"] += 1
                continue
            status = classify(new.get(key), value, tol)
            c[status] += 1
            if status == "differ" and len(c["examples"]) < 5:
                c["examples"].append(f"{key}: {value} -> {new.get(key)}")
        rows.append(c)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, default=ROOT / "results" / "revision_noresample")
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    report = {"manuscript": check_manuscript(a.new)}
    print("== manuscript values")
    for r in report["manuscript"]:
        print(f"{r['status']:7s} {r['file']}:{r['key']}  printed={r['printed']} new={r['new']}")
    bad = sum(r["status"] == "differ" for r in report["manuscript"])
    if a.ref:
        report["reference"] = check_reference(a.new, a.ref)
        print("== reference files (exact / within / differ / timing-ignored)")
        for r in report["reference"]:
            print(f"{r['file']}: {r['exact']} / {r['within']} / {r['differ']} / {r['timing']}")
            for e in r["examples"]:
                print("    ", e)
        bad += sum(r["differ"] for r in report["reference"])
    if a.out:
        a.out.write_text(json.dumps(report, indent=2, default=float))
    print("DIFFERING VALUES:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
