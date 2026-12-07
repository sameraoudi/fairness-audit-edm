#!/usr/bin/env python3
"""xAPI 20-split experiment (v2).

Design
  Data         478 unique records (raw rows 326 and 327 duplicate rows 322 and 323 respectively; removed), 7 features,
               target = non-Low performance (Medium or High)
  Splits       20 independent stratified 70/15/15 holdouts, seeds 42..61,
               stratified on outcome x gender
  Baseline     HistGradientBoostingClassifier(random_state = split seed)
  Reweighing   same learner + Kamiran-Calders weights over gender
  Thresholding ThresholdOptimizer (equalized_odds) on the frozen baseline,
               fit on the validation fold (train+val fallback if degenerate),
               randomised predict with random_state = split seed
  Adversarial  gradient-reversal network (2x64 encoder, linear head,
               64-32-2 adversary, Adam 1e-3, batch 256, 50 epochs, lambda 0.5),
               seed = split seed; inputs scaled on the training fold only
  Metric       EOD = |TPR_male - TPR_female| on the test fold
  Tests        paired Wilcoxon signed-rank, each method vs Baseline, over the
               20 splits (two-sided), with Holm correction across the 3 tests

Outputs: results/xapi/
  metrics_runs.csv, metrics_summary.csv, wilcoxon_vs_baseline.csv,
  subgroup_confusion.csv, predictions.csv, splits/split_seed<k>.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fairness_metrics import evaluate, gender_label, subgroup_confusion  # noqa: E402
from src.mitigation import (ADV_CONFIG, THRESHOLD_CONSTRAINT, fit_threshold_optimizer,  # noqa: E402
                            make_baseline, reweighing_weights, threshold_predict,
                            train_adversarial)
from src.provenance import DATA_V2, RESULTS, write_run_info  # noqa: E402
from src.splitting import SPLIT_SEEDS, FoldPreprocessor, stratified_split  # noqa: E402

OUT = RESULTS / "xapi"
METHODS = ["Baseline", "Reweighing", "Thresholding", "Adversarial"]


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main() -> None:
    (OUT / "splits").mkdir(parents=True, exist_ok=True)
    d = DATA_V2 / "xapi"
    X = pd.read_csv(d / "X.csv")
    y = pd.read_csv(d / "y.csv")["y"].astype(int)
    gender = pd.read_csv(d / "sensitive.csv", dtype={"gender": str})["gender"]
    raw_row = pd.read_csv(d / "ids.csv")["raw_row"].values
    glab = gender.map(gender_label).values
    strata = y.astype(str) + "_" + gender
    features = list(X.columns)

    runs, conf, preds = [], [], []
    for seed in SPLIT_SEEDS:
        sp = stratified_split(strata, y, seed)
        sp.save(OUT / "splits" / f"split_seed{seed}.npz")
        pp = FoldPreprocessor(numeric=features)
        X_tr, X_va, X_te = pp.fit_transform_split(X, sp)
        y_tr, y_va, y_te = y.values[sp.train], y.values[sp.val], y.values[sp.test]
        g_tr, g_va, g_te = glab[sp.train], glab[sp.val], glab[sp.test]
        trva = np.r_[sp.train, sp.val]

        out = {}
        base = make_baseline("histgb", seed).fit(X_tr, y_tr)
        out["Baseline"] = (base.predict(X_te).astype(int), "ok")
        rw = make_baseline("histgb", seed).fit(X_tr, y_tr, sample_weight=reweighing_weights(y_tr, g_tr))
        out["Reweighing"] = (rw.predict(X_te).astype(int), "ok")
        to, st = fit_threshold_optimizer(base, X_va, y_va, g_va,
                                         pp.transform(X.iloc[trva]), y.values[trva], glab[trva])
        if to is None:
            out["Thresholding"] = (None, st)
        else:
            yhat, pst = threshold_predict(to, X_te, g_te, seed)
            out["Thresholding"] = (yhat, f"fit={st}" if yhat is not None else pst)
        predict = train_adversarial(X_tr.values, y_tr, g_tr, seed)
        out["Adversarial"] = (predict(X_te.values)[0], "ok")

        for method, (yhat, status) in out.items():
            row = {"split_seed": seed, "method": method, "status": status,
                   "n_train": len(sp.train), "n_val": len(sp.val), "n_test": len(sp.test)}
            if yhat is not None:
                row.update(evaluate(y_te, yhat, gender.values[sp.test]))
                c = subgroup_confusion(y_te, yhat, g_te)
                c.insert(0, "method", method); c.insert(0, "split_seed", seed)
                conf.append(c)
                preds.append(pd.DataFrame({"split_seed": seed, "method": method,
                                           "row": sp.test, "raw_row": raw_row[sp.test],
                                           "gender": g_te, "y_true": y_te, "y_pred": yhat}))
            runs.append(row)
        print(f"split {seed}: " + ", ".join(
            f"{r['method']} EOD={r.get('EOD_gender', np.nan):.3f}" for r in runs[-4:]))

    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(OUT / "metrics_runs.csv", index=False)
    pd.concat(conf).to_csv(OUT / "subgroup_confusion.csv", index=False)
    pd.concat(preds).to_csv(OUT / "predictions.csv", index=False)

    metrics = ["accuracy", "recall", "precision", "f1", "EOD_gender", "TPR_Male", "TPR_Female"]
    summ = runs_df.groupby("method")[metrics].agg(["mean", "std", "median", "min", "max", "count"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reindex(METHODS).to_csv(OUT / "metrics_summary.csv")

    # Paired Wilcoxon: each method vs Baseline, matched on split seed
    wide = runs_df.pivot(index="split_seed", columns="method")
    tests = []
    for metric in ["EOD_gender", "recall", "accuracy"]:
        rows = []
        for m in METHODS[1:]:
            pair = wide[metric][["Baseline", m]].dropna()
            diff = pair[m] - pair["Baseline"]
            if (diff != 0).sum() == 0:
                stat, p = np.nan, 1.0
            else:
                res = wilcoxon(pair[m], pair["Baseline"], zero_method="wilcox",
                               alternative="two-sided")
                stat, p = float(res.statistic), float(res.pvalue)
            rows.append({"metric": metric, "method": m, "n_pairs": int(len(pair)),
                         "n_nonzero_diff": int((diff != 0).sum()),
                         "baseline_mean": pair["Baseline"].mean(), "method_mean": pair[m].mean(),
                         "mean_diff": diff.mean(), "median_diff": diff.median(),
                         "W": stat, "p": p})
        block = pd.DataFrame(rows)
        block["p_holm"] = holm(block["p"])
        tests.append(block)
    tests_df = pd.concat(tests, ignore_index=True)
    tests_df.to_csv(OUT / "wilcoxon_vs_baseline.csv", index=False)
    print(summ.reindex(METHODS)[[c for c in summ.columns if c.endswith(("_mean", "_std"))]].round(4).T)
    print(tests_df.round(4).to_string(index=False))

    write_run_info(OUT, "scripts/run_xapi_experiment.py",
                   {"n_records": int(len(y)), "features": features, "split_seeds": SPLIT_SEEDS,
                    "stratify": "outcome x gender", "baseline": "HistGradientBoostingClassifier",
                    "threshold_constraint": THRESHOLD_CONSTRAINT, "adversarial": ADV_CONFIG})


if __name__ == "__main__":
    main()
