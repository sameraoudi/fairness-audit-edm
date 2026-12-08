#!/usr/bin/env bash
# Reproduce every v2 result, table and figure from raw data, then run the
# Z3 verification of the deployment guardrails.
# Usage: bash scripts/run_all.sh        (run from the repository root)
set -euo pipefail
PY="${PYTHON:-python}"

"$PY" scripts/preprocess/preprocess_oulad.py   # -> data/processed_v2/oulad
"$PY" scripts/preprocess/preprocess_xapi.py    # -> data/processed_v2/xapi
# UCI: no separate preprocessing step. run_uci_sweep.py reads data/raw/uci/student-mat.csv
# directly and builds features, targets and SES per condition, because these vary across the
# sweep. (scripts/preprocess/preprocess_uci.py writes the v1 artifacts in data/processed/uci/,
# which no v2 script reads.)
"$PY" scripts/run_oulad_experiment.py          # -> results/oulad, models/v2/oulad
"$PY" scripts/run_oulad_interaction_clustered.py # -> results/oulad/interaction_test_clustered.*
"$PY" scripts/run_oulad_shap.py                # -> results/shap
"$PY" scripts/run_xapi_experiment.py           # -> results/xapi
"$PY" scripts/run_uci_sweep.py                 # -> results/uci_sweep (1,440 evaluations)
"$PY" scripts/make_figures.py                  # -> figures/fig2..fig4
"$PY" scripts/make_tables.py                   # -> results/tables

# Z3 verification (manuscript Table 6); skipped with a warning if z3-solver is missing.
if "$PY" -c "from z3 import Solver" >/dev/null 2>&1; then  # z3/ alone imports as a namespace package
    "$PY" z3/verify_guardrails.py
else
    echo "WARNING: z3-solver is not installed; skipping z3/verify_guardrails.py." >&2
    echo "         Install it with: pip install -r z3/requirements.txt" >&2
fi
