#!/usr/bin/env python3
"""Differential SHAP for the OULAD baseline (v2).

Corrects the v1 comparison, which contrasted SES quintile 0 (most deprived)
with the unknown-IMD group (missing data). v2 compares:

    Low SES  = IMD 0-20%     vs     High SES = IMD 20-100%

on the test fold of the student-disjoint split (seed 42), excluding students
with unknown IMD. SHAP values are attributions of the model's log-odds output
to features; differences between groups describe how the model's reliance on
features differs, not causal mechanisms.

Inputs : models/v2/oulad/baseline_xgb_seed42.pkl, results/oulad/split_seed42.npz
Outputs: results/shap/
  shap_values_test.csv          per test row: SHAP per feature + group labels
  mean_abs_shap_by_ses.csv      mean |SHAP| per feature, Low vs High, with
                                bootstrap 95% CI of the Low - High difference
  mean_abs_shap_by_cell.csv     mean |SHAP| per feature per Gender x SES cell
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fairness_metrics import intersectional_group  # noqa: E402
from src.provenance import DATA_V2, RESULTS, write_run_info  # noqa: E402

OUT = RESULTS / "shap"
N_BOOT, BOOT_SEED = 1000, 42


def main() -> None:
    import shap

    OUT.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "models" / "v2" / "oulad" / "baseline_xgb_seed42.pkl", "rb") as f:
        bundle = pickle.load(f)
    model, pp = bundle["model"], bundle["preprocessor"]
    test = np.load(RESULTS / "oulad" / "split_seed42.npz")["test"]

    d = DATA_V2 / "oulad"
    X = pd.read_csv(d / "X.csv")
    s = pd.read_csv(d / "sensitive.csv", dtype={"gender": str})
    X_te = pp.transform(X.iloc[test])
    s_te = s.iloc[test].reset_index(drop=True)

    sv = shap.TreeExplainer(model).shap_values(X_te)
    sv = sv[1] if isinstance(sv, list) else sv
    features = list(X_te.columns)
    shap_df = pd.DataFrame(sv, columns=features)
    shap_df["ses_binary"] = s_te["ses_binary"].values
    shap_df["cell"] = intersectional_group(s_te["gender"], s_te["ses_binary"]).values
    shap_df["row"] = test
    shap_df.to_csv(OUT / "shap_values_test.csv", index=False)

    known = shap_df[shap_df.ses_binary.isin(["Low", "High"])]
    low = np.abs(known.loc[known.ses_binary == "Low", features].values)
    high = np.abs(known.loc[known.ses_binary == "High", features].values)
    rng = np.random.default_rng(BOOT_SEED)
    boot = np.empty((N_BOOT, len(features)))
    for b in range(N_BOOT):
        boot[b] = (low[rng.integers(0, len(low), len(low))].mean(0)
                   - high[rng.integers(0, len(high), len(high))].mean(0))
    res = pd.DataFrame({
        "feature": features,
        "mean_abs_shap_Low": low.mean(0), "mean_abs_shap_High": high.mean(0),
        "diff_Low_minus_High": low.mean(0) - high.mean(0),
        "diff_CI95_low": np.percentile(boot, 2.5, axis=0),
        "diff_CI95_high": np.percentile(boot, 97.5, axis=0),
        "mean_shap_Low": known.loc[known.ses_binary == "Low", features].mean().values,
        "mean_shap_High": known.loc[known.ses_binary == "High", features].mean().values,
        "n_Low": len(low), "n_High": len(high),
        "n_unknown_excluded": int((shap_df.ses_binary == "Unknown").sum()),
    })
    res.to_csv(OUT / "mean_abs_shap_by_ses.csv", index=False)

    cell = (known.groupby("cell")[features].apply(lambda g: g.abs().mean())
            .assign(n=known.groupby("cell").size()))
    cell.to_csv(OUT / "mean_abs_shap_by_cell.csv")
    print(res.round(4).to_string(index=False))
    print(cell.round(4))
    write_run_info(OUT, "scripts/run_oulad_shap.py",
                   {"model": "models/v2/oulad/baseline_xgb_seed42.pkl", "split": "student-disjoint seed 42, test fold",
                    "groups": "SES_binary Low (IMD 0-20%) vs High; Unknown excluded",
                    "bootstrap": {"n": N_BOOT, "seed": BOOT_SEED}, "explainer": "shap.TreeExplainer (log-odds)"})


if __name__ == "__main__":
    main()
