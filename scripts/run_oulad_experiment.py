#!/usr/bin/env python3
"""OULAD fixed-split experiment (v2): student-disjoint split, 4 methods,
manuscript fairness metrics, and the Gender x SES interaction test.

Design
  Split        student-disjoint 70/15/15, stratified at student level on
               outcome x gender x SES_binary, seed 42 (src/splitting.py)
  Features     prior_education, engagement_level, assessment_signal;
               median imputation + scaling fit on the training fold only
  Groups       mitigation groups = gender x SES3 (Low / High / Unknown);
               IEOD is computed over the 4 known Gender x SES_binary cells
  Baseline     XGBoost, seed 42                          (1 run)
  Reweighing   XGBoost + Kamiran-Calders weights, seed 42 (1 run)
  Thresholding ThresholdOptimizer fit on validation; randomised predict with
               random_state = 42..61                     (20 runs)
  Adversarial  gradient-reversal network retrained with seed 42..61 (20 runs)

Outputs: results/oulad/
  split_summary.json, split_seed42.npz
  metrics_runs.csv          one row per (method, run_seed)
  metrics_summary.csv       mean / SD / min / max per method
  subgroup_confusion.csv    per (method, run_seed, Gender x SES cell)
  predictions.csv           test-set predictions for every run
  interaction_test.csv/.txt logistic regression, baseline model
models/v2/oulad/baseline_xgb_seed42.pkl  (+ fold preprocessor) for SHAP
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fairness_metrics import evaluate, gender_label, intersectional_group, subgroup_confusion  # noqa: E402
from src.mitigation import (ADV_CONFIG, THRESHOLD_CONSTRAINT, fit_threshold_optimizer,  # noqa: E402
                            make_baseline, reweighing_weights, threshold_predict,
                            train_adversarial)
from src.provenance import DATA_V2, RESULTS, write_run_info  # noqa: E402
from src.splitting import SPLIT_SEEDS, FoldPreprocessor, student_disjoint_split  # noqa: E402

SPLIT_SEED = 42
OUT = RESULTS / "oulad"
MODEL_DIR = ROOT / "models" / "v2" / "oulad"
NUMERIC = ["engagement_level", "assessment_signal"]
ORDINAL = ["prior_education"]


def load():
    d = DATA_V2 / "oulad"
    X = pd.read_csv(d / "X.csv")
    y = pd.read_csv(d / "y.csv")["y"].astype(int)
    s = pd.read_csv(d / "sensitive.csv", dtype={"gender": str})
    ids = pd.read_csv(d / "ids.csv")
    return X, y, s, ids


def interaction_test(y_true, y_pred, gender, ses_binary):
    """logit(TP) ~ Female + Low_SES + Female x Low_SES on actual positives
    with known gender and SES."""
    import statsmodels.api as sm
    df = pd.DataFrame({"y": np.asarray(y_true), "yhat": np.asarray(y_pred),
                       "g": pd.Series(np.asarray(gender)).map(gender_label),
                       "s": np.asarray(ses_binary)})
    df = df[(df.y == 1) & df.g.isin(["Male", "Female"]) & df.s.isin(["Low", "High"])].copy()
    df["correct"] = (df.yhat == 1).astype(int)
    df["Female"] = (df.g == "Female").astype(int)
    df["Low_SES"] = (df.s == "Low").astype(int)
    df["Female_x_Low_SES"] = df.Female * df.Low_SES
    Xr = sm.add_constant(df[["Female", "Low_SES", "Female_x_Low_SES"]])
    res = sm.Logit(df["correct"], Xr).fit(disp=False)
    ci = res.conf_int()
    table = pd.DataFrame({"term": res.params.index, "beta": res.params.values,
                          "SE": res.bse.values, "z": res.tvalues.values, "p": res.pvalues.values,
                          "CI95_low": ci[0].values, "CI95_high": ci[1].values})
    cells = (df.groupby(["g", "s"]).agg(n=("correct", "size"), TPR=("correct", "mean"))
             .reset_index())
    return table, cells, int(len(df)), res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    X, y, s, ids = load()
    gender, ses_bin = s["gender"], s["ses_binary"]
    mit_group = (gender.map(gender_label) + "_" + ses_bin).values   # 6 groups incl. Unknown SES

    # ---- Phase 1: student-disjoint split + verification ----------------------
    split = student_disjoint_split(ids["id_student"], y, gender, ses_bin, SPLIT_SEED)
    split.save(OUT / f"split_seed{SPLIT_SEED}.npz")
    sid = ids["id_student"].values
    summary = {"seed": SPLIT_SEED, "n_rows": int(len(y)), "n_students": int(pd.Series(sid).nunique()),
               "partitions": {}, "student_overlap": {}}
    for name, idx in [("train", split.train), ("val", split.val), ("test", split.test)]:
        summary["partitions"][name] = {
            "rows": int(len(idx)), "students": int(pd.Series(sid[idx]).nunique()),
            "positives": int(y.iloc[idx].sum()), "positive_rate": round(float(y.iloc[idx].mean()), 4),
            "female_share": round(float((gender.iloc[idx] == "1").mean()), 4),
            "low_ses_share": round(float((ses_bin.iloc[idx] == "Low").mean()), 4),
            "unknown_ses_rows": int((ses_bin.iloc[idx] == "Unknown").sum())}
    tr, va, te = (set(sid[split.train]), set(sid[split.val]), set(sid[split.test]))
    summary["student_overlap"] = {"train&val": len(tr & va), "train&test": len(tr & te),
                                  "val&test": len(va & te)}
    (OUT / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # ---- Fold preprocessing (train-only fit) ---------------------------------
    pp = FoldPreprocessor(numeric=NUMERIC, passthrough=ORDINAL)
    X_tr, X_va, X_te = pp.fit_transform_split(X, split)
    y_tr, y_va, y_te = (y.iloc[split.train].values, y.iloc[split.val].values, y.iloc[split.test].values)
    g_tr, g_va, g_te = mit_group[split.train], mit_group[split.val], mit_group[split.test]
    gen_te, ses_te = gender.iloc[split.test].values, ses_bin.iloc[split.test].values

    runs, preds_rows, conf_rows = [], [], []
    test_group = intersectional_group(pd.Series(gen_te), pd.Series(ses_te)).values

    def record(method, run_seed, yhat, status="ok"):
        m = evaluate(y_te, yhat, gen_te, ses_te)
        runs.append({"method": method, "run_seed": run_seed, "status": status, **m})
        c = subgroup_confusion(y_te, yhat, test_group)
        c.insert(0, "run_seed", run_seed); c.insert(0, "method", method)
        conf_rows.append(c)
        preds_rows.append(pd.DataFrame({"method": method, "run_seed": run_seed,
                                        "row": split.test, "id_student": sid[split.test],
                                        "y_true": y_te, "y_pred": yhat}))

    # Baseline
    base = make_baseline("xgboost", SPLIT_SEED).fit(X_tr, y_tr)
    yhat_base = base.predict(X_te).astype(int)
    record("Baseline", SPLIT_SEED, yhat_base)
    with open(MODEL_DIR / "baseline_xgb_seed42.pkl", "wb") as f:
        pickle.dump({"model": base, "preprocessor": pp, "split_seed": SPLIT_SEED}, f)

    # Reweighing
    rw = make_baseline("xgboost", SPLIT_SEED).fit(X_tr, y_tr, sample_weight=reweighing_weights(y_tr, g_tr))
    record("Reweighing", SPLIT_SEED, rw.predict(X_te).astype(int))

    # Thresholding: fit once on validation, randomised predict per seed
    to, fit_status = fit_threshold_optimizer(base, X_va, y_va, g_va)
    for seed in SPLIT_SEEDS:
        yhat, st = threshold_predict(to, X_te, g_te, seed) if to is not None else (None, fit_status)
        if yhat is None:
            runs.append({"method": "Thresholding", "run_seed": seed, "status": st})
        else:
            record("Thresholding", seed, yhat, status=f"fit={fit_status}")

    # Adversarial: retrain per seed
    for seed in SPLIT_SEEDS:
        predict = train_adversarial(X_tr.values, y_tr, g_tr, seed)
        record("Adversarial", seed, predict(X_te.values)[0])
        print(f"  adversarial seed {seed} done")

    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(OUT / "metrics_runs.csv", index=False)
    pd.concat(conf_rows).to_csv(OUT / "subgroup_confusion.csv", index=False)
    pd.concat(preds_rows).to_csv(OUT / "predictions.csv", index=False)

    metrics = ["accuracy", "recall", "precision", "f1", "EOD_gender", "IEOD",
               "TPR_Male", "TPR_Female"]
    summ = runs_df.groupby("method")[metrics].agg(["mean", "std", "min", "max", "count"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reindex(["Baseline", "Reweighing", "Thresholding", "Adversarial"])
    summ.to_csv(OUT / "metrics_summary.csv")

    # ---- Interaction test on the baseline ------------------------------------
    table, cells, n, res = interaction_test(y_te, yhat_base, gen_te, ses_te)
    table.to_csv(OUT / "interaction_test.csv", index=False)
    cells.to_csv(OUT / "interaction_cells.csv", index=False)
    n_test_known = int(np.isin(ses_te, ["Low", "High"]).sum())
    lines = ["OULAD baseline (XGBoost, student-disjoint split seed 42)",
             f"Test rows: {len(y_te)}; with known gender and SES: {n_test_known}; "
             f"actual positives among those (regression N): {n}",
             "Model: logit(correctly identified) ~ Female + Low_SES + Female x Low_SES", "",
             table.to_string(index=False, float_format=lambda v: f"{v:.4f}"), "",
             cells.to_string(index=False, float_format=lambda v: f"{v:.4f}"), "",
             f"LR test p = {res.llr_pvalue:.3g}; pseudo-R2 = {res.prsquared:.4f}"]
    (OUT / "interaction_test.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(summ[[c for c in summ.columns if c.endswith(("_mean", "_std"))]].round(4).T)

    # ---- Supplementary: baseline split sensitivity (20 student-disjoint splits)
    # Not a manuscript method run; quantifies how much the fixed-split baseline
    # IEOD/EOD depend on which students land in the test set.
    sens_rows = []
    for seed in SPLIT_SEEDS:
        sp = student_disjoint_split(ids["id_student"], y, gender, ses_bin, seed)
        p2 = FoldPreprocessor(numeric=NUMERIC, passthrough=ORDINAL)
        a, _, c = p2.fit_transform_split(X, sp)
        mdl = make_baseline("xgboost", seed).fit(a, y.iloc[sp.train].values)
        m = evaluate(y.iloc[sp.test].values, mdl.predict(c).astype(int),
                     gender.iloc[sp.test].values, ses_bin.iloc[sp.test].values)
        sens_rows.append({"split_seed": seed, **m})
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(OUT / "baseline_split_sensitivity.csv", index=False)
    print("Baseline across 20 student-disjoint splits:\n",
          sens_df[["recall", "EOD_gender", "IEOD", "TPR_Female_Low"]].describe().round(4))

    write_run_info(OUT, "scripts/run_oulad_experiment.py",
                   {"split_seed": SPLIT_SEED, "run_seeds": SPLIT_SEEDS, "features": NUMERIC + ORDINAL,
                    "mitigation_groups": "gender x SES3 (Low/High/Unknown)",
                    "threshold_constraint": THRESHOLD_CONSTRAINT, "threshold_fit": fit_status,
                    "adversarial": ADV_CONFIG})


if __name__ == "__main__":
    main()
