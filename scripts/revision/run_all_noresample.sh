#!/bin/sh
# Re-run every cohort-dependent experiment (no-resampling protocol). Run from the repo root.
set -e
export PYTHONIOENCODING=utf-8
python scripts/revision/enumerate_v2.py
python scripts/revision/run_revision_experiments.py grid main rules completeness export conformance t08b ablation cpt baselines --force
python scripts/revision/run_review_checks.py
python scripts/revision/run_step3_ablation.py
python scripts/revision/fhir_example.py
python scripts/revision/run_step3_scalability.py
python scripts/revision/make_figure6_v2.py
python scripts/revision/make_figures.py
# Strengthening analyses (results/strengthening/); need z3-solver and sdv from requirements.txt
python scripts/revision/sat_analysis.py
python scripts/revision/run_strengthening.py weights features baselines
python scripts/revision/run_second_domain.py
