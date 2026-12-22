"""
Second-domain demonstration: primary headache criteria (ICHD-3).

Every criterion below was read on 2026-12-22 from the official ICHD-3 web
edition (https://ichd-3.org/, (c) International Headache Society) pages
1.1 Migraine without aura, 2.1/2.2/2.3 Tension-type headache subtypes and
3.1 Cluster headache. Nothing was written from memory. The encoding is a
simplified, discretised reading of those criteria; the simplifications are
listed in SIMPLIFICATIONS. It has not been reviewed by a headache specialist.
"""
from itertools import product
from typing import Dict, List

import numpy as np
import pandas as pd

DIAGNOSES: List[str] = ["migraine_without_aura", "infrequent_episodic_tth", "frequent_episodic_tth",
                        "chronic_tth", "cluster_headache", "other"]
# attack duration bands (hours); edges at the thresholds of the criteria
DUR_EDGES = [0, 0.25, 0.5, 1, 3, 4, 72, 168, np.inf]
DUR_LABELS = ["<15 min", "15-30 min", "30 min-1 h", "1-3 h", "3-4 h", "4-72 h", "72 h-7 d", ">7 d"]
DUR_REP = [0.1, 0.35, 0.75, 2.0, 3.5, 24.0, 120.0, 240.0]
DAYS = ["<1 day/month", "1-14 days/month", ">=15 days/month"]
ATTACKS = ["<5", "5-9", ">=10"]
PER_DAY = ["<0.5/day", "0.5-8/day", ">8/day"]
INTENSITY = ["mild", "moderate", "severe"]
CELL_DIMS: Dict[str, List] = {
    "attack_duration": DUR_LABELS, "days_per_month": DAYS, "n_attacks": ATTACKS,
    "sustained_gt_3_months": [False, True], "attacks_per_day": PER_DAY,
    "unilateral": [False, True], "pulsating": [False, True], "intensity": INTENSITY,
    "aggravated_by_activity": [False, True], "nausea_or_vomiting": [False, True],
    "photophobia": [False, True], "phonophobia": [False, True],
    "autonomic_ipsilateral": [False, True], "restlessness": [False, True],
}
SIMPLIFICATIONS = [
    "Attack counts are banded (<5, 5-9, >=10); 'at least 10 episodes' for tension-type headache uses >=10.",
    "Chronic tension-type headache criterion B 'lasting hours to days, or unremitting' is read as >=1 h.",
    "Chronic tension-type headache allows 'mild nausea' in the criteria; nausea is binary here (any nausea or vomiting).",
    "Cluster headache note on attacks outside the stated range for part of the time course is not encoded.",
    "Criterion 'not better accounted for by another ICHD-3 diagnosis' is not encoded; overlaps are reported instead.",
    "Chronic migraine, migraine with aura, probable subtypes and secondary headaches are not encoded.",
]
PROVENANCE = [
    ("migraine_without_aura", "ICHD-3 1.1", "A >=5 attacks; B 4-72 h; C >=2 of unilateral, pulsating, moderate/severe, aggravated; D nausea/vomiting or photophobia+phonophobia"),
    ("infrequent_episodic_tth", "ICHD-3 2.1", "A >=10 episodes on <1 day/month; B 30 min-7 d; C >=2 of bilateral, pressing, mild/moderate, not aggravated; D no nausea/vomiting, <=1 of photo/phonophobia"),
    ("frequent_episodic_tth", "ICHD-3 2.2", "As 2.1 with 1-14 days/month for >3 months"),
    ("chronic_tth", "ICHD-3 2.3", "A >=15 days/month for >3 months; B hours to days or unremitting; C, D as 2.1 (simplified)"),
    ("cluster_headache", "ICHD-3 3.1", "A >=5 attacks; B severe unilateral pain 15-180 min; C autonomic sign or restlessness; D 1 every other day to 8/day"),
    ("other", "-", "residual class: no constraint"),
]


def check_cells(df: pd.DataFrame, dx: str) -> np.ndarray:
    """True where the (cell, diagnosis) pair satisfies the criteria."""
    dur = df["attack_duration"].map(DUR_LABELS.index).to_numpy()
    days = df["days_per_month"].map(DAYS.index).to_numpy()
    att = df["n_attacks"].map(ATTACKS.index).to_numpy()
    pday = df["attacks_per_day"].map(PER_DAY.index).to_numpy()
    inten = df["intensity"].map(INTENSITY.index).to_numpy()
    uni, pul, agg = (df[c].to_numpy(bool) for c in ("unilateral", "pulsating", "aggravated_by_activity"))
    nv, ph, pp = (df[c].to_numpy(bool) for c in ("nausea_or_vomiting", "photophobia", "phonophobia"))
    aut, rest, sus = (df[c].to_numpy(bool) for c in ("autonomic_ipsilateral", "restlessness",
                                                      "sustained_gt_3_months"))
    if dx == "migraine_without_aura":
        c = (uni.astype(int) + pul + (inten >= 1) + agg) >= 2
        return (att >= 1) & (dur == 5) & c & (nv | (ph & pp))
    if dx.endswith("tth"):
        b = (dur >= 2) & (dur <= 6)
        if dx == "chronic_tth":
            b = dur >= 3
        c = ((~uni).astype(int) + (~pul) + (inten <= 1) + (~agg)) >= 2
        d = ~nv & ((ph.astype(int) + pp) <= 1)
        a = {"infrequent_episodic_tth": (att == 2) & (days == 0),
             "frequent_episodic_tth": (att == 2) & (days == 1) & sus,
             "chronic_tth": (days == 2) & sus}[dx]
        return a & b & c & d
    if dx == "cluster_headache":
        return (att >= 1) & uni & (inten == 2) & (dur >= 1) & (dur <= 3) & (aut | rest) & (pday == 1)
    return np.ones(len(df), bool)


def all_cells() -> pd.DataFrame:
    sizes = [len(v) for v in CELL_DIMS.values()]
    codes = np.indices(sizes, dtype=np.int8).reshape(len(sizes), -1)
    return pd.DataFrame({k: np.asarray(v, dtype=object)[codes[i]] for i, (k, v) in enumerate(CELL_DIMS.items())})
