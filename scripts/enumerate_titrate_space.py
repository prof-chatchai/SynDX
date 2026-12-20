"""
Enumerate the discretised TiTrATE space and count valid configurations.

Writes:
    results/titrate_enumeration.json      summary counts (overall + per diagnosis)
    results/titrate_valid_cells.csv.gz    every valid cell, decoded

Run:
    python scripts/enumerate_titrate_space.py
"""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from syndx.phase1_knowledge import titrate_enumerator as te  # noqa: E402


def main() -> None:
    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    check = te.cross_check(n=20000, seed=42)
    if check["n_agree"] != check["n_checked"]:
        raise SystemExit(f"Vectorised constraints disagree with check_constraints: {check}")

    valid = te.enumerate_space()
    decoded = te.decode(valid)
    total = te.total_cells()

    per_dx = decoded["diagnosis"].value_counts().sort_index().to_dict()
    tt_dx = (
        decoded[["timing", "trigger", "diagnosis"]].drop_duplicates().shape[0]
    )
    summary = {
        "dimensions": {k: len(v) for k, v in te.DIMENSIONS.items()},
        "total_cells": int(total),
        "valid_cells": int(len(valid)),
        "valid_fraction": len(valid) / total,
        "valid_timing_trigger_diagnosis_triples": int(tt_dx),
        "valid_cells_per_diagnosis": {k: int(v) for k, v in per_dx.items()},
        "n_diagnoses_with_specific_constraints": 6,
        "cross_check": check,
    }
    (out_dir / "titrate_enumeration.json").write_text(json.dumps(summary, indent=2))
    decoded.to_csv(out_dir / "titrate_valid_cells.csv.gz", index=False, compression="gzip")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
