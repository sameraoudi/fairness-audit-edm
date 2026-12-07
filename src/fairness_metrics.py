"""Fairness metrics exactly as defined in the manuscript.

Positive class = Pass / success (y = 1). TPR therefore measures how often a
group's successful students are recognised as successful.

    EOD  = | TPR_male - TPR_female |
    IEOD = max_g TPR_g - min_g TPR_g   over g in Gender x SES_binary
           (Female_Low, Female_High, Male_Low, Male_High; Unknown SES excluded)

A cell with no actual positives has undefined TPR and is excluded from the
max/min; the number of cells used is reported alongside every IEOD.

These replace the v1 pipeline's fairlearn `equalized_odds_difference` over
SES quintile, which is max(TPR gap, FPR gap) over a different group set.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

GENDER_LABELS = {"0": "Male", "1": "Female"}
INTERSECTIONAL_CELLS = ["Female_Low", "Female_High", "Male_Low", "Male_High"]


def gender_label(g) -> str:
    return GENDER_LABELS.get(str(g).strip().split(".")[0], "Unknown")


def ses_binary_from_quintile(q) -> str:
    """OULAD: IMD 0-20% (quintile 0) -> Low; 20-100% -> High; unknown -> Unknown."""
    try:
        v = int(float(q))
    except (TypeError, ValueError):
        return "Unknown"
    if v == 0:
        return "Low"
    if 1 <= v <= 4:
        return "High"
    return "Unknown"


def intersectional_group(gender: pd.Series, ses_binary: pd.Series) -> pd.Series:
    return gender.map(gender_label).astype(str) + "_" + ses_binary.astype(str)


def subgroup_confusion(y_true, y_pred, group) -> pd.DataFrame:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    group = np.asarray(group).astype(str)
    rows = []
    for g in sorted(pd.unique(group)):
        m = group == g
        yt, yp = y_true[m], y_pred[m]
        tp = int(((yt == 1) & (yp == 1)).sum()); fn = int(((yt == 1) & (yp == 0)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum()); tn = int(((yt == 0) & (yp == 0)).sum())
        rows.append({"group": g, "n": int(m.sum()), "n_pos": tp + fn, "TP": tp, "FN": fn,
                     "FP": fp, "TN": tn,
                     "TPR": tp / (tp + fn) if tp + fn else np.nan,
                     "FPR": fp / (fp + tn) if fp + tn else np.nan})
    return pd.DataFrame(rows)


def tpr_by_group(y_true, y_pred, group) -> Dict[str, float]:
    t = subgroup_confusion(y_true, y_pred, group)
    return dict(zip(t["group"], t["TPR"]))


def gender_eod(y_true, y_pred, gender) -> float:
    """EOD = |TPR_male - TPR_female|."""
    tpr = tpr_by_group(y_true, y_pred, pd.Series(np.asarray(gender)).map(gender_label))
    m, f = tpr.get("Male", np.nan), tpr.get("Female", np.nan)
    return float(abs(m - f)) if np.isfinite(m) and np.isfinite(f) else np.nan


def ieod(y_true, y_pred, gender, ses_binary):
    """IEOD over the four Gender x SES_binary cells. Returns (value, n_cells_used)."""
    grp = intersectional_group(pd.Series(np.asarray(gender)), pd.Series(np.asarray(ses_binary)))
    keep = grp.isin(INTERSECTIONAL_CELLS).values
    if keep.sum() == 0:
        return np.nan, 0
    tpr = tpr_by_group(np.asarray(y_true)[keep], np.asarray(y_pred)[keep], grp[keep])
    vals = [v for v in tpr.values() if np.isfinite(v)]
    if len(vals) < 2:
        return np.nan, len(vals)
    return float(max(vals) - min(vals)), len(vals)


def evaluate(y_true, y_pred, gender, ses_binary=None) -> Dict[str, float]:
    """Utility + fairness metrics for one prediction vector."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "positive_rate": float(y_pred.mean()),
        "EOD_gender": gender_eod(y_true, y_pred, gender),
    }
    g_tpr = tpr_by_group(y_true, y_pred, pd.Series(np.asarray(gender)).map(gender_label))
    out["TPR_Male"] = g_tpr.get("Male", np.nan)
    out["TPR_Female"] = g_tpr.get("Female", np.nan)
    if ses_binary is not None:
        val, n_cells = ieod(y_true, y_pred, gender, ses_binary)
        out["IEOD"] = val
        out["IEOD_cells_used"] = n_cells
        grp = intersectional_group(pd.Series(np.asarray(gender)), pd.Series(np.asarray(ses_binary)))
        cell_tpr = tpr_by_group(y_true, y_pred, grp)
        for c in INTERSECTIONAL_CELLS:
            out[f"TPR_{c}"] = cell_tpr.get(c, np.nan)
    return out
