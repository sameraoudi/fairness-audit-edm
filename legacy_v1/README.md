# Legacy v1 Pipeline (Superseded)

These files are from the original v1 pipeline (December 2025 – September 2026). They are preserved for audit traceability but are **not** the basis of the revised manuscript.

Known issues documented in the v2 reconciliation:
- Row-level OULAD splitting with 755 students in both train and test
- Scaler and imputer fitted on full dataset before splitting
- Fairness metric was fairlearn equalized_odds_difference over SES quintile, not the manuscript's EOD/IEOD
- OULAD used 3 features; manuscript incorrectly described 12
- xAPI used 1 feature; manuscript incorrectly described 16
- Figures contained placeholder, interpolated, or simulated values

The authoritative pipeline is in the repository root. See `results/RECONCILIATION.md`.
