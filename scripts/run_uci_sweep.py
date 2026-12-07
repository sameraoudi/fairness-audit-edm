#!/usr/bin/env python3
"""UCI Student Performance design-sensitivity sweep (v2).

Grid (1,440 method-level evaluations)
  20 split seeds (42..61)
  x 3 outcome thresholds      G3 >= 10, G3 >= 11, G3 >= 12   (1 = pass)
  x 2 feature settings        with_G1G2: prior_education, engagement_level,
                                         assessment_signal = mean(G1, G2)
                              no_G1G2:   prior_education, engagement_level
  x 3 SES definitions         mother:   Mjob
                              father:   Fjob
                              combined: Mjob, with Fjob as tiebreaker when the
                                        mother's occupation is "other"
  x 4 methods                 Baseline (XGBoost), Reweighing, Thresholding,
                              Adversarial

Definitions
  Data           student-mat.csv (395 students, one row each)
  Features       prior_education = Medu (0..4); engagement_level = -absences;
                 assessment_signal = (G1 + G2) / 2 (period grades, 0..20)
  SES_binary     occupation in {at_home, other} -> Low;
                 {services, health, teacher} -> High
                 combined: Mjob decides unless Mjob == "other" (not rankable),
                 in which case Fjob decides with the same rule.
  Splits         stratified 70/15/15 on outcome x gender. For a given
                 (threshold, seed) the split is identical across feature
                 settings and SES definitions, so those comparisons are paired.
  Mitigation     groups = Gender x SES_binary (4 groups) under the condition's
                 SES definition
  Thresholding   fit on validation; refit on train+val if a group is degenerate
                 in validation (status recorded per run)
  Metric         IEOD = max - min TPR over the 4 Gender x SES_binary cells
                 (cells with no actual positives in the test fold are excluded;
                 cells used are recorded)
  Collapse       IEOD >= 0.9

Outputs: results/uci_sweep/
  runs.csv               1,440 rows, one per evaluation
  subgroups.csv          per-run Gender x SES cell confusion counts
  predictions.csv        per-run test predictions
  summary_by_condition.csv, collapse_and_worst_recall.csv, method_rankings.csv
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fairness_metrics import evaluate, intersectional_group, subgroup_confusion  # noqa: E402
from src.mitigation import (ADV_CONFIG, THRESHOLD_CONSTRAINT, fit_threshold_optimizer,  # noqa: E402
                            make_baseline, reweighing_weights, threshold_predict,
                            train_adversarial)
from src.provenance import RESULTS, write_run_info  # noqa: E402
from src.splitting import SPLIT_SEEDS, FoldPreprocessor, stratified_split  # noqa: E402

RAW = ROOT / "data" / "raw" / "uci" / "student-mat.csv"
OUT = RESULTS / "uci_sweep"
THRESHOLDS = [10, 11, 12]
FEATURE_SETTINGS = {"with_G1G2": ["prior_education", "engagement_level", "assessment_signal"],
                    "no_G1G2": ["prior_education", "engagement_level"]}
SES_DEFS = ["mother", "father", "combined"]
METHODS = ["Baseline", "Reweighing", "Thresholding", "Adversarial"]
COLLAPSE_IEOD = 0.9
LOW_JOBS, HIGH_JOBS = {"at_home", "other"}, {"services", "health", "teacher"}


def job_binary(job: str) -> str:
    j = str(job).strip().lower()
    if j in LOW_JOBS:
        return "Low"
    if j in HIGH_JOBS:
        return "High"
    return "Unknown"


def ses_binary(df: pd.DataFrame, definition: str) -> pd.Series:
    if definition == "mother":
        return df["Mjob"].map(job_binary)
    if definition == "father":
        return df["Fjob"].map(job_binary)
    if definition == "combined":
        m = df["Mjob"].str.strip().str.lower()
        return pd.Series(np.where(m == "other", df["Fjob"].map(job_binary), df["Mjob"].map(job_binary)),
                         index=df.index)
    raise ValueError(definition)


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW, sep=";")
    df["gender"] = df["sex"].map({"M": "0", "F": "1"})
    df["prior_education"] = df["Medu"].astype(float)
    df["engagement_level"] = -df["absences"].astype(float)
    df["assessment_signal"] = (df["G1"].astype(float) + df["G2"].astype(float)) / 2.0
    return df


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    gender = df["gender"].values
    runs, subs, preds = [], [], []

    for thr in THRESHOLDS:
        y = (df["G3"] >= thr).astype(int)
        for seed in SPLIT_SEEDS:
            sp = stratified_split(y.astype(str) + "_" + df["gender"], y, seed)
            y_tr, y_va, y_te = y.values[sp.train], y.values[sp.val], y.values[sp.test]
            trva = np.r_[sp.train, sp.val]
            for (fset, feats), sdef in itertools.product(FEATURE_SETTINGS.items(), SES_DEFS):
                ses = ses_binary(df, sdef).values
                grp = intersectional_group(pd.Series(gender), pd.Series(ses)).values
                g_tr, g_va, g_te = grp[sp.train], grp[sp.val], grp[sp.test]
                pp = FoldPreprocessor(numeric=feats)
                X_tr, X_va, X_te = pp.fit_transform_split(df[feats], sp)

                out = {}
                base = make_baseline("xgboost", seed).fit(X_tr, y_tr)
                out["Baseline"] = (base.predict(X_te).astype(int), "ok")
                rw = make_baseline("xgboost", seed).fit(
                    X_tr, y_tr, sample_weight=reweighing_weights(y_tr, g_tr))
                out["Reweighing"] = (rw.predict(X_te).astype(int), "ok")
                to, st = fit_threshold_optimizer(base, X_va, y_va, g_va,
                                                 pp.transform(df[feats].iloc[trva]), y.values[trva], grp[trva])
                if to is None:
                    out["Thresholding"] = (None, st)
                else:
                    yhat, pst = threshold_predict(to, X_te, g_te, seed)
                    out["Thresholding"] = (yhat, f"fit={st}" if yhat is not None else pst)
                predict = train_adversarial(X_tr.values, y_tr, g_tr, seed)
                out["Adversarial"] = (predict(X_te.values)[0], "ok")

                cond = {"threshold": f"G3>={thr}", "features": fset, "ses_def": sdef, "split_seed": seed}
                for method, (yhat, status) in out.items():
                    row = {**cond, "method": method, "status": status, "n_test": len(sp.test),
                           "test_positives": int(y_te.sum())}
                    if yhat is not None:
                        row.update(evaluate(y_te, yhat, gender[sp.test], ses[sp.test]))
                        row["collapse"] = bool(row["IEOD"] >= COLLAPSE_IEOD) if np.isfinite(row["IEOD"]) else False
                        c = subgroup_confusion(y_te, yhat, g_te)
                        for k, v in {**cond, "method": method}.items():
                            c[k] = v
                        subs.append(c)
                        preds.append(pd.DataFrame({**cond, "method": method, "row": sp.test,
                                                   "y_true": y_te, "y_pred": yhat}))
                    runs.append(row)
            print(f"G3>={thr} seed {seed}: {len(runs)} evaluations")

    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(OUT / "runs.csv", index=False)
    pd.concat(subs).to_csv(OUT / "subgroups.csv", index=False)
    pd.concat(preds).to_csv(OUT / "predictions.csv", index=False)

    keys = ["threshold", "features", "ses_def", "method"]
    summ = runs_df.groupby(keys).agg(
        n=("IEOD", "size"), n_ieod_defined=("IEOD", "count"),
        IEOD_mean=("IEOD", "mean"), IEOD_sd=("IEOD", "std"), IEOD_max=("IEOD", "max"),
        recall_mean=("recall", "mean"), recall_sd=("recall", "std"), recall_min=("recall", "min"),
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        EOD_gender_mean=("EOD_gender", "mean"), collapses=("collapse", "sum")).reset_index()
    summ.to_csv(OUT / "summary_by_condition.csv", index=False)

    overall = runs_df.groupby("method").agg(
        evaluations=("method", "size"), failed=("status", lambda s: int(s.str.startswith("failed").sum())),
        threshold_fit_trainval=("status", lambda s: int((s == "fit=train+val").sum())),
        collapses_ieod_ge_0_9=("collapse", "sum"), IEOD_max=("IEOD", "max"),
        worst_recall=("recall", "min"), IEOD_mean=("IEOD", "mean"), recall_mean=("recall", "mean"))
    overall = overall.reindex(METHODS)
    overall.to_csv(OUT / "collapse_and_worst_recall.csv")

    # Ranking of methods by mean IEOD (1 = lowest disparity) within each condition
    ranks = summ.copy()
    ranks["rank_IEOD"] = ranks.groupby(["threshold", "features", "ses_def"])["IEOD_mean"].rank(method="min")
    rank_wide = ranks.pivot_table(index=["threshold", "features", "ses_def"], columns="method",
                                  values="rank_IEOD").reindex(columns=METHODS)
    rank_wide["best_method"] = rank_wide.idxmin(axis=1)
    rank_wide.to_csv(OUT / "method_rankings.csv")

    print(f"Total evaluations: {len(runs_df)}")
    print(overall.round(4).to_string())
    print(rank_wide["best_method"].value_counts().to_string())

    write_run_info(OUT, "scripts/run_uci_sweep.py",
                   {"thresholds": THRESHOLDS, "feature_settings": FEATURE_SETTINGS, "ses_defs": SES_DEFS,
                    "split_seeds": SPLIT_SEEDS, "stratify": "outcome x gender",
                    "collapse_ieod": COLLAPSE_IEOD, "threshold_constraint": THRESHOLD_CONSTRAINT,
                    "adversarial": ADV_CONFIG})


if __name__ == "__main__":
    main()
