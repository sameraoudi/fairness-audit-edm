#!/usr/bin/env python3
"""Student-cluster-robust standard errors for the OULAD interaction regression.

The student-disjoint split keeps every student in a single partition, but a
student with several registrations can still contribute several rows to the
test fold, and those rows are not independent. This script refits the same
regression as scripts/run_oulad_experiment.py,

    logit(correctly identified) ~ Female + Low_SES + Female x Low_SES

on the same actual-positive test rows with known gender and SES, and reports
the original (independent-rows) standard errors next to cluster-robust ones
with id_student as the cluster variable (statsmodels cov_type="cluster").

No model is retrained: the Baseline predictions are read from
results/oulad/predictions.csv.

Inputs : results/oulad/predictions.csv (Baseline rows), data/processed_v2/oulad/sensitive.csv
Outputs: results/oulad/interaction_test_clustered.csv
         results/oulad/interaction_test_clustered.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.provenance import DATA_V2, RESULTS  # noqa: E402

OUT = RESULTS / "oulad"
TERMS = ["Female", "Low_SES", "Female_x_Low_SES"]


def main() -> None:
    import statsmodels.api as sm

    pred = pd.read_csv(OUT / "predictions.csv")
    base = pred[pred.method == "Baseline"].copy()
    s = pd.read_csv(DATA_V2 / "oulad" / "sensitive.csv", dtype={"gender": str})
    base = base.join(s[["gender", "ses_binary"]], on="row")

    # Same selection and coding as interaction_test() in run_oulad_experiment.py
    d = base[(base.y_true == 1) & base.gender.isin(["0", "1"])
             & base.ses_binary.isin(["Low", "High"])].copy()
    d["correct"] = (d.y_pred == 1).astype(int)
    d["Female"] = (d.gender == "1").astype(int)
    d["Low_SES"] = (d.ses_binary == "Low").astype(int)
    d["Female_x_Low_SES"] = d.Female * d.Low_SES
    X = sm.add_constant(d[TERMS])

    orig = sm.Logit(d["correct"], X).fit(disp=False)
    clus = sm.Logit(d["correct"], X).fit(disp=False, cov_type="cluster",
                                         cov_kwds={"groups": d["id_student"].values})
    ci_o, ci_c = orig.conf_int(), clus.conf_int()
    table = pd.DataFrame({
        "term": orig.params.index, "beta": orig.params.values,
        "SE": orig.bse.values, "SE_clustered": clus.bse.values,
        "z": orig.tvalues.values, "z_clustered": clus.tvalues.values,
        "p": orig.pvalues.values, "p_clustered": clus.pvalues.values,
        "CI95_low": ci_o[0].values, "CI95_high": ci_o[1].values,
        "CI95_low_clustered": ci_c[0].values, "CI95_high_clustered": ci_c[1].values,
    })
    table.to_csv(OUT / "interaction_test_clustered.csv", index=False)

    test_per_student = base.groupby("id_student").size().value_counts().sort_index()
    reg_per_student = d.groupby("id_student").size().value_counts().sort_index()
    lines = [
        "OULAD baseline interaction regression with student-cluster-robust SEs",
        "Model: logit(correctly identified) ~ Female + Low_SES + Female x Low_SES",
        f"Regression N = {len(d)} actual-positive test rows from {d.id_student.nunique()} students "
        f"(clusters = id_student)",
        "Test-fold registrations per student (all test rows): "
        + ", ".join(f"{k}: {v}" for k, v in test_per_student.items()),
        "Regression rows per student: " + ", ".join(f"{k}: {v}" for k, v in reg_per_student.items()),
        "",
        table.to_string(index=False, float_format=lambda v: f"{v:.4f}"),
    ]
    (OUT / "interaction_test_clustered.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
