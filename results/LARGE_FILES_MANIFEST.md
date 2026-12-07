# Large output files excluded from git

These files are too large for the repository (limit: 5 MB per file). They are listed in
`.gitignore`, included in the Zenodo archive, and regenerated exactly by
`bash scripts/run_all.sh` (the pipeline is deterministic; check with the MD5 below).

| File | Size | MD5 | Description |
|---|---|---|---|
| `results/oulad/predictions.csv` | 6,599,153 bytes (6.3 MB) | `9ef4dc81c54d5010d4e4de7aea205767` | Per-row OULAD test-fold predictions for every method and run: 205,464 rows (4,892 test rows × 42 runs: Baseline and Reweighing × 1, Thresholding × 20 predict seeds, Adversarial × 20 training seeds). Columns: `method, run_seed, row, id_student, y_true, y_pred`. Produced by `scripts/run_oulad_experiment.py`. |
