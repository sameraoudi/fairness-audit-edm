#!/usr/bin/env python3
"""
Script Name   : preprocess_xapi.py
Description   : Preprocessing pipeline (v2) for xAPI-Edu-Data
                (https://www.kaggle.com/datasets/aljarah/xAPI-Edu-Data).

Target        : non-Low performance (Medium or High) -> 1; Low -> 0.
                (Class: M/H -> 1, L -> 0. 353 of 478 unique records are positive.)

v2 changes (manuscript revision, Education Sciences):
  - Exact duplicate rows are removed (480 raw -> 478 unique records): raw rows
    326 and 327 duplicate rows 322 and 323 respectively (0-based row index).
  - 7 predictive features are exported instead of 1 (see FEATURES).
  - No scaler or imputer is fit here; scaling (only needed for the
    adversarial network) is fit per training fold downstream.
  - Outputs go to data/processed_v2/xapi/ so the v1 artifacts in
    data/processed/ remain reproducible.

Feature-selection rationale
  Included (7):
    raisedhands, VisITedResources, AnnouncementsView, Discussion
        - the 4 behavioural interaction counts (0-100) logged by the LMS
    StudentAbsenceDays          Under-7 -> 0, Above-7 -> 1  (attendance)
    ParentAnsweringSurvey       Yes -> 1, No -> 0           (parental involvement)
    ParentschoolSatisfaction    Good -> 1, Bad -> 0         (parental involvement)
  Excluded:
    gender                       sensitive attribute (kept in sensitive.csv only)
    NationalITy, PlaceofBirth    nationality / origin proxies; fairness-relevant
                                 attributes rather than learning behaviour
    StageID, GradeID, SectionID, Topic, Semester
                                 course/cohort identifiers; high-cardinality
                                 context with no behavioural meaning
    Relation                     which parent is responsible (Father/Mum); a
                                 family-structure attribute, not behaviour
  So the feature set is 4 behavioural counts + 3 attendance/parental-involvement
  indicators. It is NOT "predominantly behavioural interaction counts" beyond
  the 4 of 7 that are.

Outputs       : data/processed_v2/xapi/
                - X.csv, y.csv, sensitive.csv (gender: "0" = M, "1" = F)
                - ids.csv (raw_row: 0-based row index in the raw CSV)
                - feature_metadata.json

Author        : Dr. Samer Aoudi
ORCID         : 0000-0003-3887-0119
Created On    : 2025-Dec-10  (v2 revision 2026-Dec)
License       : MIT License
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RAW_FILE = Path("data/raw/xapi/xAPI-Edu-Data.csv")
OUT_DIR = Path("data/processed_v2/xapi")

BEHAVIOURAL = ["raisedhands", "VisITedResources", "AnnouncementsView", "Discussion"]
BINARY_MAPS = {
    "StudentAbsenceDays": {"Under-7": 0, "Above-7": 1},
    "ParentAnsweringSurvey": {"No": 0, "Yes": 1},
    "ParentschoolSatisfaction": {"Bad": 0, "Good": 1},
}
FEATURES = BEHAVIOURAL + list(BINARY_MAPS)
TARGET_MAP = {"L": 0, "M": 1, "H": 1}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW_FILE)
    raw["raw_row"] = range(len(raw))
    content_cols = [c for c in raw.columns if c != "raw_row"]

    dup_mask = raw.duplicated(subset=content_cols, keep="first")
    df = raw.loc[~dup_mask].reset_index(drop=True)
    print(f"[xAPI] {len(raw)} raw rows, {int(dup_mask.sum())} exact duplicates removed "
          f"-> {len(df)} unique (dropped raw rows: {raw.loc[dup_mask, 'raw_row'].tolist()})")

    y = df["Class"].str.strip().str.upper().map(TARGET_MAP)
    if y.isna().any():
        raise ValueError("Unexpected Class values")

    X = df[BEHAVIOURAL].apply(pd.to_numeric, errors="raise").astype(float)
    for col, mapping in BINARY_MAPS.items():
        mapped = df[col].str.strip().map(mapping)
        if mapped.isna().any():
            raise ValueError(f"Unexpected values in {col}: {df.loc[mapped.isna(), col].unique()}")
        X[col] = mapped.astype(float)

    sensitive = pd.DataFrame({"gender": df["gender"].str.strip().str.upper().map({"M": "0", "F": "1"})})
    if sensitive["gender"].isna().any():
        raise ValueError("Unexpected gender values")

    X[FEATURES].to_csv(OUT_DIR / "X.csv", index=False)
    pd.DataFrame({"y": y.astype(int)}).to_csv(OUT_DIR / "y.csv", index=False)
    sensitive.to_csv(OUT_DIR / "sensitive.csv", index=False)
    df[["raw_row"]].to_csv(OUT_DIR / "ids.csv", index=False)
    with open(OUT_DIR / "feature_metadata.json", "w") as f:
        json.dump({"features": FEATURES, "behavioural": BEHAVIOURAL,
                   "binary_context": list(BINARY_MAPS),
                   "target": "non-Low performance (Medium or High) = 1",
                   "n_raw": int(len(raw)), "n_duplicates_removed": int(dup_mask.sum()),
                   "n_unique": int(len(df)), "n_positive": int(y.sum())}, f, indent=2)
    print(f"[xAPI] Done: {len(df)} records, {int(y.sum())} positive, {len(FEATURES)} features -> {OUT_DIR}")


if __name__ == "__main__":
    main()
