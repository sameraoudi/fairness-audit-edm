#!/usr/bin/env python3
"""
Script Name   : preprocess_oulad.py
Description   : Preprocessing pipeline (v2) for the Open University Learning
                Analytics Dataset (OULAD).

                v2 changes (manuscript revision, Education Sciences):
                - NO scaler or imputer is fit here. Features are exported raw;
                  imputation and scaling are fit on the training fold only
                  (src/splitting.py::FoldPreprocessor).
                - id_student / code_module / code_presentation are exported to
                  ids.csv so that splits can be student-disjoint.
                - sensitive.csv gains ses_binary (Low = IMD 0-20%, High = IMD
                  20-100%, Unknown = missing IMD).
                - Outputs go to data/processed_v2/oulad/ so the v1 artifacts in
                  data/processed/ (used by the legacy models and the
                  experiments/ reference scripts) are left untouched.

Input Data    : data/raw/oulad/
                - studentInfo.csv, studentVle.csv, studentAssessment.csv,
                  assessments.csv

Outputs       : data/processed_v2/oulad/
                - X.csv          3 raw features (see FEATURES below)
                - y.csv          1 = Pass/Distinction, 0 = Fail/Withdrawn
                - sensitive.csv  gender, ses_quintile, ses_binary, age_band, disability
                - ids.csv        id_student, code_module, code_presentation
                                 (row-aligned with X/y/sensitive)
                - feature_metadata.json

Features (3)  :
  prior_education    highest_education mapped ordinally 0..4, unknown -> 5
  engagement_level   total VLE clicks in the module presentation; registrations
                     with no VLE records are set to 0 clicks (a definitional
                     value, not a statistical imputation)
  assessment_signal  weight-averaged score on NON-EXAM assessments (TMA/CMA).
                     TEMPORAL SCOPE: aggregated over the WHOLE presentation,
                     i.e. it uses assessment results available only by the end
                     of the course. Models using it are end-of-course
                     classifiers, not early-warning predictors. Missing values
                     (no non-exam submissions) are left as NaN and median-imputed
                     per training fold downstream.

imd_band is NOT a feature; it defines the sensitive SES attributes only.

Author        : Dr. Samer Aoudi
Affiliation   : Higher Colleges of Technology (HCT), UAE
ORCID         : 0000-0003-3887-0119
Created On    : 2025-Dec-10  (v2 revision 2026-Dec)
License       : MIT License
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw/oulad")
OUT_DIR = Path("data/processed_v2/oulad")

FEATURES = ["prior_education", "engagement_level", "assessment_signal"]
KEYS = ["id_student", "code_module", "code_presentation"]

# Strict ordinal mapping for education (Low -> High); unknown -> 5
EDUCATION_MAP = {
    "No Formal quals": 0,
    "Lower Than A Level": 1,
    "A Level or Equivalent": 2,
    "HE Qualification": 3,
    "Post Graduate Qualification": 4,
}


def read_csv_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def imd_to_ses_quintile(imd) -> int:
    """IMD band -> quintile 0..4 (0 = most deprived, 0-20%); unknown -> -1."""
    if pd.isna(imd):
        return -1
    s = str(imd).strip()
    if "unknown" in s.lower():
        return -1
    try:
        decile_start = int(s.split("-")[0].replace("%", "").strip())
        return int(np.clip(decile_start // 20, 0, 4))
    except ValueError:
        return -1


def ses_quintile_to_binary(q: int) -> str:
    """Low = IMD 0-20% (quintile 0); High = quintiles 1-4; Unknown = -1."""
    if q == 0:
        return "Low"
    if 1 <= q <= 4:
        return "High"
    return "Unknown"


def final_result_to_target(fr) -> float:
    """Positive class = success: Pass or Distinction -> 1; Fail or Withdrawn -> 0."""
    if pd.isna(fr):
        return np.nan
    s = str(fr).strip().lower()
    if s in {"pass", "distinction"}:
        return 1.0
    if s in {"fail", "withdrawn"}:
        return 0.0
    return np.nan


def weighted_assessment_signal(student_assess: pd.DataFrame, assess: pd.DataFrame) -> pd.DataFrame:
    """Weighted mean score over NON-EXAM assessments for the whole presentation.

    Exams are excluded to avoid direct target leakage. Note the temporal scope:
    every TMA/CMA in the presentation is included, so this is end-of-course
    information (see module docstring).
    """
    a = assess[assess["assessment_type"] != "Exam"].copy()
    merged = student_assess.merge(
        a[["id_assessment", "code_module", "code_presentation", "weight"]],
        on="id_assessment", how="inner")
    merged["weight"] = pd.to_numeric(merged["weight"], errors="coerce").fillna(0.0)
    merged["score"] = pd.to_numeric(merged["score"], errors="coerce")

    def agg_fn(g: pd.DataFrame) -> pd.Series:
        scores, weights = g["score"], g["weight"]
        if weights.sum() > 0 and scores.notna().any():
            ws = np.nansum(scores.values * weights.values)
            wsum = np.nansum(weights.values * (~scores.isna()).values.astype(float))
            val = ws / wsum if wsum > 0 else np.nan
        else:
            val = scores.mean()  # courses whose non-exam items all have weight 0
        return pd.Series({"assessment_signal": val})

    return merged.groupby(KEYS, dropna=False).apply(agg_fn).reset_index()


def vle_engagement(student_vle: pd.DataFrame) -> pd.DataFrame:
    sv = student_vle.copy()
    sv["sum_click"] = pd.to_numeric(sv["sum_click"], errors="coerce")
    return (sv.groupby(KEYS, dropna=False)["sum_click"].sum(min_count=1)
            .reset_index().rename(columns={"sum_click": "engagement_level"}))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[OULAD] Loading raw data...")
    s_info = read_csv_required(RAW_DIR / "studentInfo.csv")
    s_vle = read_csv_required(RAW_DIR / "studentVle.csv")
    s_assess = read_csv_required(RAW_DIR / "studentAssessment.csv")
    assess = read_csv_required(RAW_DIR / "assessments.csv")

    print("[OULAD] Engineering features...")
    df = (s_info
          .merge(vle_engagement(s_vle), on=KEYS, how="left")
          .merge(weighted_assessment_signal(s_assess, assess), on=KEYS, how="left"))

    # Target
    df["y"] = df["final_result"].map(final_result_to_target)
    df = df.dropna(subset=["y"]).reset_index(drop=True)
    df["y"] = df["y"].astype(int)

    # Sensitive attributes (never in X)
    df["gender"] = df["gender"].astype(str).str.strip().map({"M": "0", "F": "1"}).fillna("Unknown")
    df["ses_quintile"] = df["imd_band"].map(imd_to_ses_quintile)
    df["ses_binary"] = df["ses_quintile"].map(ses_quintile_to_binary)
    df["age_band"] = df["age_band"].astype(str)
    df["disability"] = df["disability"].map({"Y": 1, "N": 0}).fillna(0).astype(int)

    # Features: raw, unscaled. No data-dependent imputation here.
    df["prior_education"] = df["highest_education"].map(EDUCATION_MAP).fillna(5).astype(int)
    df["engagement_level"] = pd.to_numeric(df["engagement_level"], errors="coerce").fillna(0.0)
    df["assessment_signal"] = pd.to_numeric(df["assessment_signal"], errors="coerce")  # NaN kept

    df[FEATURES].to_csv(OUT_DIR / "X.csv", index=False)
    df[["y"]].to_csv(OUT_DIR / "y.csv", index=False)
    df[["gender", "ses_quintile", "ses_binary", "age_band", "disability"]].to_csv(
        OUT_DIR / "sensitive.csv", index=False)
    df[KEYS].to_csv(OUT_DIR / "ids.csv", index=False)
    with open(OUT_DIR / "feature_metadata.json", "w") as f:
        json.dump({"features": FEATURES,
                   "numeric_scaled_per_fold": ["engagement_level", "assessment_signal"],
                   "ordinal_passthrough": ["prior_education"],
                   "missing_assessment_signal": int(df["assessment_signal"].isna().sum()),
                   "n_rows": int(len(df)),
                   "n_students": int(df["id_student"].nunique())}, f, indent=2)
    print(f"[OULAD] Done: {len(df)} registrations, {df['id_student'].nunique()} students "
          f"-> {OUT_DIR}")


if __name__ == "__main__":
    main()
