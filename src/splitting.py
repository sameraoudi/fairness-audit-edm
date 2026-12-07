"""Train/validation/test splitting and fold-level preprocessing.

Two guarantees this module provides, both missing from the v1 pipeline:

1. **Student-disjoint splits** (OULAD). A student with several module
   registrations is assigned, with all of their rows, to exactly one partition.
   Stratification happens at the student level on outcome x gender x SES_binary.
2. **No preprocessing leakage.** Imputation medians and scaling parameters are
   fit on the training fold only and then applied to validation and test.

Seeds 42-61 are the 20 split seeds used throughout the manuscript.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SPLIT_SEEDS: List[int] = list(range(42, 62))
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15


# ---------------------------------------------------------------------------
# Stratification helpers
# ---------------------------------------------------------------------------
def _safe_strata(labels: pd.Series, fallback: pd.Series, min_count: int = 2) -> pd.Series:
    """Replace strata with < min_count members by their fallback label.

    train_test_split cannot stratify on singleton strata. Rare strata fall back
    to a coarser label (normally the outcome alone). If the fallback is itself
    too rare, the row is pooled into a single "rare" stratum.
    """
    labels = labels.astype(str).copy()
    fallback = fallback.astype(str)
    counts = labels.value_counts()
    rare = labels.map(counts) < min_count
    labels[rare] = "fb_" + fallback[rare]
    counts = labels.value_counts()
    still_rare = labels.map(counts) < min_count
    labels[still_rare] = "rare"
    return labels


def _three_way(units: np.ndarray, strata: pd.Series, fallback: pd.Series, seed: int):
    """Split an array of units 70/15/15, stratified, with deterministic seed."""
    strata = pd.Series(np.asarray(strata)).astype(str)
    fallback = pd.Series(np.asarray(fallback)).astype(str)
    pos = np.arange(len(units))
    p_train, p_temp = train_test_split(
        pos, test_size=VAL_FRAC + TEST_FRAC,
        stratify=_safe_strata(strata, fallback).values, random_state=seed)
    st_temp = _safe_strata(strata.iloc[p_temp].reset_index(drop=True),
                           fallback.iloc[p_temp].reset_index(drop=True))
    p_val, p_test = train_test_split(
        p_temp, test_size=TEST_FRAC / (VAL_FRAC + TEST_FRAC),
        stratify=st_temp.values, random_state=seed)
    units = np.asarray(units)
    return units[p_train], units[p_val], units[p_test]


@dataclass
class Split:
    seed: int
    train: np.ndarray            # positional row indices
    val: np.ndarray
    test: np.ndarray
    info: Dict = field(default_factory=dict)

    def save(self, path) -> None:
        np.savez(path, train=self.train, val=self.val, test=self.test, seed=self.seed)


# ---------------------------------------------------------------------------
# Row-level stratified split (xAPI, UCI: one row per student)
# ---------------------------------------------------------------------------
def stratified_split(strata: Sequence, outcome: Sequence, seed: int) -> Split:
    """70/15/15 row-level split stratified on `strata` (falls back to outcome)."""
    strata = pd.Series(np.asarray(strata)).astype(str)
    outcome = pd.Series(np.asarray(outcome)).astype(str)
    rows = np.arange(len(strata))
    tr, va, te = _three_way(rows, strata, outcome, seed)
    return Split(seed, np.sort(tr), np.sort(va), np.sort(te))


# ---------------------------------------------------------------------------
# Student-disjoint split (OULAD)
# ---------------------------------------------------------------------------
def student_level_labels(student_id: pd.Series, y: pd.Series, gender: pd.Series,
                         ses_binary: pd.Series) -> pd.DataFrame:
    """Collapse registrations to one stratification label per student.

    outcome  : majority outcome over the student's registrations (ties -> 1)
    gender   : constant per student in OULAD (first value)
    SES      : most frequent SES_binary value (Unknown only if all unknown)
    """
    df = pd.DataFrame({"sid": student_id.values, "y": y.values,
                       "g": gender.astype(str).values, "s": ses_binary.astype(str).values})

    def ses_mode(s: pd.Series) -> str:
        known = s[s != "Unknown"]
        return known.mode().iloc[0] if len(known) else "Unknown"

    agg = df.groupby("sid").agg(
        y=("y", lambda v: int(v.mean() >= 0.5)),
        g=("g", "first"),
        s=("s", ses_mode),
        n_reg=("y", "size"),
    ).reset_index()
    agg["stratum"] = agg["y"].astype(str) + "_" + agg["g"] + "_" + agg["s"]
    return agg


def student_disjoint_split(student_id: pd.Series, y: pd.Series, gender: pd.Series,
                           ses_binary: pd.Series, seed: int) -> Split:
    """70/15/15 split in which every student lands in exactly one partition."""
    stu = student_level_labels(student_id, y, gender, ses_binary)
    s_tr, s_va, s_te = _three_way(stu["sid"].values, stu["stratum"], stu["y"], seed)
    sid = student_id.values
    part = {"train": np.flatnonzero(np.isin(sid, s_tr)),
            "val": np.flatnonzero(np.isin(sid, s_va)),
            "test": np.flatnonzero(np.isin(sid, s_te))}
    info = {k: {"rows": int(len(v)), "students": int(pd.Series(sid[v]).nunique())}
            for k, v in part.items()}
    split = Split(seed, part["train"], part["val"], part["test"], info)
    assert_student_disjoint(student_id, split)
    return split


def assert_student_disjoint(student_id: pd.Series, split: Split) -> Dict[str, int]:
    sid = np.asarray(student_id)
    a, b, c = (set(sid[split.train]), set(sid[split.val]), set(sid[split.test]))
    overlaps = {"train&val": len(a & b), "train&test": len(a & c), "val&test": len(b & c)}
    if any(overlaps.values()):
        raise AssertionError(f"Split is not student-disjoint: {overlaps}")
    n_rows = len(split.train) + len(split.val) + len(split.test)
    if n_rows != len(sid) or len(np.unique(np.r_[split.train, split.val, split.test])) != len(sid):
        raise AssertionError("Split does not partition all rows exactly once")
    return overlaps


# ---------------------------------------------------------------------------
# Fold-level preprocessing
# ---------------------------------------------------------------------------
class FoldPreprocessor:
    """Median-impute and standardise numeric columns using training data only.

    Columns in `passthrough` (e.g. ordinal codes) are imputed with the training
    median if needed but not scaled.
    """

    def __init__(self, numeric: Sequence[str], passthrough: Sequence[str] = (), scale: bool = True):
        self.numeric = list(numeric)
        self.passthrough = list(passthrough)
        self.scale = scale
        self.medians_: Optional[pd.Series] = None
        self.scaler_: Optional[StandardScaler] = None

    @property
    def columns(self) -> List[str]:
        return self.passthrough + self.numeric

    def fit(self, X_train: pd.DataFrame) -> "FoldPreprocessor":
        X = X_train[self.columns].astype(float)
        self.medians_ = X.median()
        if self.scale and self.numeric:
            self.scaler_ = StandardScaler().fit(X[self.numeric].fillna(self.medians_[self.numeric]))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[self.columns].astype(float).fillna(self.medians_)
        if self.scaler_ is not None:
            out[self.numeric] = self.scaler_.transform(out[self.numeric])
        return out

    def fit_transform_split(self, X: pd.DataFrame, split: Split):
        self.fit(X.iloc[split.train])
        return (self.transform(X.iloc[split.train]),
                self.transform(X.iloc[split.val]),
                self.transform(X.iloc[split.test]))
