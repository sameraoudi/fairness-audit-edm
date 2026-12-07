#!/usr/bin/env bash
# Reproduce every v2 result, table and figure from raw data.
# Usage: bash scripts/run_all.sh        (run from the repository root)
set -euo pipefail
PY="${PYTHON:-python}"

"$PY" scripts/preprocess/preprocess_oulad.py   # -> data/processed_v2/oulad
"$PY" scripts/preprocess/preprocess_xapi.py    # -> data/processed_v2/xapi
"$PY" scripts/run_oulad_experiment.py          # -> results/oulad, models/v2/oulad
"$PY" scripts/run_oulad_shap.py                # -> results/shap
"$PY" scripts/run_xapi_experiment.py           # -> results/xapi
"$PY" scripts/run_uci_sweep.py                 # -> results/uci_sweep (1,440 evaluations)
"$PY" scripts/make_figures.py                  # -> figures/fig2..fig4
"$PY" scripts/make_tables.py                   # -> results/tables
