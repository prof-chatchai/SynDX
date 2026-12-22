# Changelog

## Unreleased

- stabilize package imports and add lightweight compatibility modules
- add package smoke coverage and CLI entry point validation
- align `pyproject.toml` metadata with package dependencies and scripts

## 2.0.1 (release candidate, tag kais-v201-rc)
- Exact pins in requirements.txt; Dockerfile installs without dependency resolution beyond the pins.
- scripts/revision/run_all_noresample.sh now re-runs every experiment (the earlier script skipped cached sections).
- New: sat_analysis.py (z3 encoding, overlap, redundancy, mutation testing), run_strengthening.py (fair baselines, weight and feature sensitivity), run_second_domain.py with phase1_knowledge/headache_criteria.py (ICHD-3), verify_results.py, make_manifest.py, light tests and CI workflow.
- results/strengthening/ holds the new results; results/SHA256SUMS lists all result files.
