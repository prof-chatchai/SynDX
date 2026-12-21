"""Export final-cohort records as FHIR R4 Bundles and validate their structure.

Structural validation uses the `fhir.resources` (R4B) pydantic models. No
terminology binding (SNOMED CT / LOINC codes) is produced: concepts are given
as text only. Writes results/revision_noresample/fhir_example_bundle.json and
results/revision_noresample/fhir_validation.json.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision_noresample"


def to_bundle(r: pd.Series) -> dict:
    pid = r["case_id"]
    pref = {"reference": f"Patient/{pid}"}

    def obs(code, value):
        o = {"resourceType": "Observation", "id": f"{pid}-{code}", "status": "final",
             "code": {"text": code}, "subject": pref}
        if isinstance(value, bool):
            o["valueBoolean"] = value
        elif isinstance(value, (int, float)):
            o["valueQuantity"] = {"value": float(value), "unit": "h" if code == "episode-duration" else "1"}
        else:
            o["valueString"] = str(value)
        return o

    entries = [
        {"resourceType": "Patient", "id": pid, "gender": "female" if r["sex_female"] == 1 else "male",
         "extension": [{"url": "https://example.org/fhir/StructureDefinition/synthetic-age",
                        "valueInteger": int(r["age"])}]},
        {"resourceType": "Condition", "id": f"{pid}-dx", "subject": pref,
         "code": {"text": r["diagnosis"]},
         "verificationStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-ver-status",
                                            "code": "provisional"}]}},
        obs("timing-pattern", r["timing"]), obs("trigger", r["trigger"]),
        obs("episode-duration", float(r["duration_h"])),
        obs("head-impulse-test-abnormal", bool(r["hit_abnormal"])), obs("nystagmus", r["nystagmus"]),
        obs("skew-deviation", bool(r["skew"])), obs("dix-hallpike-positive", bool(r["dix_positive"])),
        obs("hearing-symptoms", bool(r["hearing"])), obs("migraine-history", bool(r["migraine"])),
        obs("hypertension", bool(r["htn"])), obs("cardiovascular-disease", bool(r["cvd"])),
    ]
    return {"resourceType": "Bundle", "id": f"bundle-{pid}", "type": "collection",
            "meta": {"tag": [{"system": "http://terminology.hl7.org/CodeSystem/v3-ActReason",
                              "code": "HTEST", "display": "test health data"}]},
            "entry": [{"fullUrl": f"urn:uuid:{e['resourceType']}-{e['id']}", "resource": e} for e in entries]}


def main():
    from fhir.resources.R4B.bundle import Bundle
    df = pd.read_csv(OUT / "final_cohort.csv")
    n_ok, errors = 0, []
    for _, r in df.iterrows():
        try:
            Bundle.model_validate(to_bundle(r))
            n_ok += 1
        except Exception as e:  # report, do not hide
            errors.append(str(e)[:200])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fhir_example_bundle.json").write_text(json.dumps(to_bundle(df.iloc[0]), indent=2))
    json.dump({"validator": "fhir.resources R4B pydantic models (structure only)", "n_records": len(df),
               "n_valid": n_ok, "first_errors": errors[:5],
               "terminology_binding": "none (text-only concepts)"},
              open(OUT / "fhir_validation.json", "w"), indent=2)
    print(n_ok, len(df), errors[:2])


if __name__ == "__main__":
    main()
