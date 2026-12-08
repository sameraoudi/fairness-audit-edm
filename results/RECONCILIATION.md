# Reconciliation: manuscript tables and figures → code and outputs (pipeline v2)

Every v2 number below is produced by `bash scripts/run_all.sh` from the raw data in
`data/raw/`. A full rerun reproduced all 64 deterministic output files byte-for-byte
(checked with MD5 checksums), and the 2 clustered-SE outputs added since are also
deterministic; [`MANIFEST.md`](MANIFEST.md) lists them with their checksums.
Each output directory also has a `run_info.json` recording package versions, git HEAD and
configuration. Section 6 covers cross-platform reproducibility.

Environment used: Python 3.9.6, numpy 2.0.2, pandas 2.3.3, scikit-learn 1.5.2, xgboost 1.7.6,
fairlearn 0.13.0, torch 2.8.0, shap 0.49.1, statsmodels 0.14.6, scipy 1.13.1 (pinned in
`requirements.txt`). scikit-learn must be below 1.6, because xgboost 1.7.6 fails inside
fairlearn's ThresholdOptimizer on 1.6.

## 1. Map of artifacts

| Manuscript item | Output file(s) | Script | Configuration |
|---|---|---|---|
| **Table 2**: dataset descriptives | `results/tables/table2_descriptives.{csv,md}` | `scripts/make_tables.py` | Reads `data/processed_v2/` and the raw UCI file |
| **Table 4**: Gender × SES interaction test | `results/tables/table4_interaction.{csv,md}` ← `results/oulad/interaction_test_clustered.{csv,txt}`, `interaction_test.{csv,txt}`, `interaction_cells.csv` | `scripts/run_oulad_experiment.py` (predictions, unclustered fit), `scripts/run_oulad_interaction_clustered.py` (clustered SEs) | Baseline XGBoost, student-disjoint test fold (seed 42); actual positives with known gender and SES (N = 2,199 rows from 2,079 students); `logit(correct) ~ Female + Low_SES + Female×Low_SES`. Table 4 reports student-cluster-robust SEs (cluster = `id_student`), because 120 students contribute 2 rows each; unclustered SE and p are shown alongside |
| **Table 5**: mitigation comparison | `results/tables/table5_mitigation.{csv,md}` ← `results/oulad/metrics_runs.csv`, `results/xapi/metrics_runs.csv`, `results/xapi/wilcoxon_vs_baseline.csv`, `results/uci_sweep/runs.csv` | `scripts/make_tables.py` | See section 2 |
| UCI design-sensitivity results | `results/tables/uci_sweep_summary.md`, `uci_sweep_collapse.md`; `results/uci_sweep/summary_by_condition.csv`, `method_rankings.csv`, `runs.csv` (1,440 rows) | `scripts/run_uci_sweep.py` | 20 splits × 3 thresholds × 2 feature sets × 3 SES definitions × 4 methods |
| **Table 6**: Z3 guardrails | stdout of `z3/verify_guardrails.py` | `z3/verify_guardrails.py` | Weakened-model counterexample uses constructed values (IEOD 0.10 vs v2 OULAD baseline 0.173, recall 0.30, collapse 0, subgroup_min 200, seed SD 0.01) that fail only the recall guard; see section 4 |
| **Figure 2**: OULAD TPR heatmap | `figures/fig2_oulad_baseline_tpr_heatmap.{png,pdf}` | `scripts/make_figures.py` | `results/oulad/subgroup_confusion.csv`, Baseline rows |
| **Figure 3**: xAPI box plots | `figures/fig3_xapi_eod_recall_boxplots.{png,pdf}` | `scripts/make_figures.py` | `results/xapi/metrics_runs.csv` |
| **Figure 4**: SHAP by SES | `figures/fig4_oulad_shap_by_ses.{png,pdf}` | `scripts/make_figures.py` ← `scripts/run_oulad_shap.py` | `results/shap/mean_abs_shap_by_ses.csv` (Low = IMD 0–20% vs High; unknown IMD excluded) |
| OULAD split sensitivity (supplementary) | `results/oulad/baseline_split_sensitivity.csv` | `scripts/run_oulad_experiment.py` | Baseline on 20 student-disjoint splits |

Tables 1 and 3 and any other figures are not covered here; I didn't know their
content. Map them before submission.

## 2. Protocols

**OULAD** (32,593 registrations, 28,785 students)
- **Split:** student-disjoint 70/15/15, stratified at student level on outcome × gender × SES_binary, seed 42. Row indices are saved in `results/oulad/split_seed42.npz` (arrays `train`, `val`, `test`); `results/oulad/split_summary.json` has the counts and overlap check.
  - Train: 22,801 rows / 20,149 students. Val: 4,900 / 4,318. Test: 4,892 / 4,318.
  - Student overlap between partitions: 0 / 0 / 0.
- **Features:** `prior_education`, `engagement_level`, `assessment_signal`. Median imputation and scaling are fit on the training fold only.
- **Methods:**
  - Baseline and Reweighing: XGBoost, single run each.
  - Thresholding: ThresholdOptimizer (equalized_odds), fit on validation; 20 randomised predicts with seeds 42–61.
  - Adversarial: retrained with seeds 42–61.
- **Mitigation groups:** gender × SES3 (Low / High / Unknown).
- **Metrics:** EOD = |TPR_M − TPR_F|; IEOD = max − min TPR over the 4 known Gender × SES_binary cells.

**xAPI** (478 unique records; raw rows 326 and 327 duplicate rows 322 and 323 respectively and were removed; 0-based row index)
- 7 features: 4 behavioural counts, plus absence days and two parental-involvement indicators.
- 20 independent stratified 70/15/15 splits (outcome × gender), seeds 42–61, saved in `results/xapi/splits/split_seed<k>.npz`.
- HistGradientBoosting baseline; mitigation on gender.
- Metric: EOD on gender.
- Paired two-sided Wilcoxon signed-rank test of each method vs Baseline, with Holm correction.

**UCI** (`student-mat.csv`, 395 students)
- Pass = G3 ≥ {10, 11, 12}.
- Features with G1/G2: Medu, −absences and mean(G1, G2). Without G1/G2: the first two only.
- SES_binary: occupation in {at_home, other} = Low, else High. Three versions: Mjob, Fjob, and combined (Mjob, but Fjob when Mjob = "other").
- Splits: stratified on outcome × gender, so they are identical across feature sets and SES definitions for a given threshold and seed.
- Mitigation groups: Gender × SES_binary.

## 3. What changed vs. the values quoted in the manuscript or README

| Claim | Old value | v2 value | Status |
|---|---|---|---|
| OULAD baseline IEOD | 0.110 (row-level split) | **0.173** (student-disjoint, seed 42); 0.136 ± 0.031 over 20 splits (range 0.087–0.181) | **Changed.** The fixed-split IEOD depends heavily on the split |
| OULAD gender TPR gap | ~9 pp | **7.9 pp** (0.888 vs 0.809); Female β = −0.555, p = 0.0001 | Direction and significance hold; size is smaller |
| OULAD Gender × SES interaction | p = 0.642 | **p = 0.347** (β = −0.279, student-clustered SE; 0.348 unclustered) | Still not significant; the "no double disadvantage" conclusion holds. Female main effect p = 0.0001 with or without clustering |
| OULAD: Thresholding vs Adversarial | Thresholding reduced disparity | IEOD 0.029 ± 0.015 vs 0.192 ± 0.010; EOD 0.014 vs 0.124 | Holds |
| OULAD: does Adversarial help? | — | It *worsens* both metrics vs Baseline (IEOD 0.192 vs 0.173; EOD 0.124 vs 0.079) | New finding |
| xAPI: no method improves gender EOD | No significant improvement | Baseline 0.060 ± 0.056. Reweighing p = 0.858, Thresholding p = 0.074 (in the *worse* direction), Adversarial p = 1.000; Holm-adjusted p ≥ 0.22 | Holds |
| xAPI feature count | 16 | **7** | The manuscript needs revising |
| UCI: no catastrophic collapse in 1,440 evaluations | No collapse | **6 runs with IEOD ≥ 0.9** (Baseline 3, Reweighing 2, Adversarial 1) and **44 runs with recall = 0** (Thresholding 22, Adversarial 22) | **Contradicted as worded.** See section 4 |
| UCI: Thresholding at G3 ≥ 12, no G1/G2 | IEOD 0.253, recall 0.223 | Pooled over SES definitions: IEOD 0.263 ± 0.256, recall 0.209 ± 0.215. By definition: mother 0.227 / 0.174, father 0.208 / 0.210, combined 0.353 / 0.242 | **Not reproduced exactly.** Close in size and the same qualitative point |
| UCI: rankings depend on design | Design sensitivity | The best method by mean IEOD varies across the 18 conditions (Adversarial 7, Thresholding 5, Reweighing 5, Baseline 1). With G1/G2 removed, Baseline IEOD roughly doubles at G3 ≥ 11 and G3 ≥ 12 | Holds |
| SHAP SES comparison | Quintile 0 vs unknown IMD | Low vs High SES. Low-SES students have higher mean \|SHAP\| for `engagement_level` (+0.141, CI [+0.018, +0.263]) and `assessment_signal` (+0.083, CI [+0.006, +0.157]); `prior_education` shows no difference | Corrected comparison. These are attributions, not causal effects |

## 4. Issues to resolve before resubmission

1. **UCI "collapse".**
   - The 6 runs with IEOD ≥ 0.9 are small-cell artefacts. In each, one Gender × SES test cell has only 2–4 actual positives, so a single cell's TPR of 0 or 1 sets the maximum.
   - The 44 runs with recall = 0 predict no passes at all. They are reported as IEOD = 0, which is "perfect fairness".
   - All of these runs are at G3 ≥ 12 without G1/G2 (one is at G3 ≥ 11).
   - The manuscript should either define collapse precisely, for example as IEOD ≥ 0.9 *with* a minimum number of positives per cell, and/or recall = 0. Or it should say that degenerate solutions do occur in the hardest condition. This is also the strongest empirical argument for the recall guard.
2. **Z3 counterexample (resolved).** The old values (0.253 / 0.412 / 0.223) did not appear in the v2 outputs. No v2 run can replace them: in the UCI condition where a method improves IEOD while recall falls below 0.70 (G3 ≥ 12, no G1/G2; 59 such runs), Gender × SES test cells have between 2 and 12 actual positives, all well below the 50 required by guard G4, and IEOD varies across splits with SD 0.16–0.30 (G5 needs ≤ 0.05), so these runs fail G4 and G5 as well as the recall guard. `z3/verify_guardrails.py` now uses constructed values that fail only the recall guard: IEOD 0.10 vs the v2 OULAD baseline 0.173, recall 0.30, collapse 0, subgroup_min 200, seed SD 0.01. Table 6 in the manuscript should be updated to match and should describe the counterexample as constructed.
3. **The OULAD fixed-split IEOD is split-sensitive**: SD 0.031 across 20 student-disjoint splits. I'd report the 20-split distribution next to the seed-42 value.
4. **`assessment_signal` is end-of-course information**: it uses non-exam assessments from the whole presentation. The OULAD models should be described as end-of-course classifiers, not early-warning systems. 6,780 registrations (20.8%) have no non-exam assessment, and the fold-level median imputation hides the fact that this missingness is strongly linked to withdrawal.
5. **Thresholding constraint:** v2 keeps fairlearn's `equalized_odds` constraint, as in v1. The manuscript should say so, since the evaluation metric is TPR-only.

## 5. Legacy (v1) artifacts superseded by v2

These have been moved to `legacy_v1/` (see `legacy_v1/README.md`) and are **not** used by any v2 table or figure:

- **Legacy pipeline:** `legacy_v1/train_baselines.py`, `train_mitigation_standard.py`, `train_mitigation_adversarial.py`, `generate_final_results.py`, `audit_fairness.py`, `plot_pareto.py`, `plot_additional_figures.py`, and `run.py`. They read the v1 artifacts in `data/processed/` and `splits/` (not in the repository). They use a row-level split, preprocessing fit on the full data, fairlearn equalized-odds over SES quintile, and 1 xAPI feature.
- `legacy_v1/results/`: `final_paper_results.csv`, `fairness_audit_*.json`, `baseline_performance.csv`, `pipeline_log.txt`, `uci_adversarial_epoch_metrics.csv`
- **Hardcoded or simulated figures — do not use:**
  - `legacy_v1/figures/figure2_pareto_oulad.png` (values typed into `plot_pareto.py`)
  - `legacy_v1/figures/fig3_intersectional_heatmap.png` (placeholder and interpolated values)
  - `legacy_v1/figures/fig4_differential_shap.png` (typed-in SHAP values, including a "Demographics" feature the model never had)
  - `legacy_v1/figures/fig5_model_collapse.png` (synthetic curve)
- `legacy_v1/figures/fig4_model_collapse.png` comes from v1 per-epoch logs of the old UCI setup.

## 6. Reproducibility across platforms

Deterministic reproducibility is verified on the development platform (macOS, Python 3.9.6).
Cross-platform validation (Windows 11, Python 3.10.11) reproduced all deterministic outputs
exactly. Stochastic methods (Adversarial Debiasing and, in one UCI Reweighing run, Reweighing)
may show floating-point differences across platforms; aggregates agree to three decimal places
and no conclusion is affected.

`bash scripts/run_all.sh` ends by running `z3/verify_guardrails.py` (Table 6) if
z3-solver is installed, and prints a warning and skips it otherwise. UCI has no separate
preprocessing step: `scripts/run_uci_sweep.py` builds features, targets and SES from
`data/raw/uci/student-mat.csv` for each condition.
