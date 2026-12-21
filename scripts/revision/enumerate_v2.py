"""Enumerate the discretised space under the v2 criteria constraints.

Writes results/revision_noresample/enumeration_v2.json and results/revision_noresample/rule_provenance.csv.
Valid cells are written to results/revision_noresample/valid_cells_v2.csv.gz (not committed).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from syndx.phase1_knowledge import criteria_v2 as cv  # noqa: E402

OUT = ROOT / "results" / "revision_noresample"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    valid = cv.enumerate_valid_cells()
    total = cv.total_cells()
    per_dx = valid["diagnosis"].value_counts().reindex(cv.DIAGNOSES).fillna(0).astype(int)
    old = json.loads((ROOT / "results" / "titrate_enumeration.json").read_text())
    summary = {
        "constraint_set": "v2 (published-criteria derived)",
        "n_dimensions": len(cv.CELL_DIMS) + 1,
        "dimension_sizes": {"diagnosis": len(cv.DIAGNOSES), **{k: len(v) for k, v in cv.CELL_DIMS.items()}},
        "total_cells": int(total),
        "valid_cells": int(len(valid)),
        "valid_fraction": len(valid) / total,
        "valid_cells_per_diagnosis": per_dx.to_dict(),
        "valid_timing_trigger_diagnosis_triples": int(valid[["timing", "trigger", "diagnosis"]].drop_duplicates().shape[0]),
        "v1_comparison": {"total_cells": old["total_cells"], "valid_cells": old["valid_cells"],
                          "n_diagnoses": 16, "note": "legacy constraint set, sensitivity comparison only"},
    }
    (OUT / "enumeration_v2.json").write_text(json.dumps(summary, indent=2))
    cv.provenance_table().to_csv(OUT / "rule_provenance.csv", index=False)
    valid.to_csv(OUT / "valid_cells_v2.csv.gz", index=False, compression="gzip")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
