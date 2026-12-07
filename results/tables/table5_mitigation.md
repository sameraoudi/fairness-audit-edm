| Dataset                                                            | Method       |   Runs | Accuracy      | Recall        | EOD (gender)   | IEOD (gender × SES)   | p vs baseline (EOD)    |
|:-------------------------------------------------------------------|:-------------|-------:|:--------------|:--------------|:---------------|:----------------------|:-----------------------|
| OULAD                                                              | Baseline     |      1 | 0.835         | 0.851         | 0.079          | 0.173                 |                        |
| OULAD                                                              | Reweighing   |      1 | 0.836         | 0.853         | 0.077          | 0.172                 |                        |
| OULAD                                                              | Thresholding |     20 | 0.806 ± 0.004 | 0.856 ± 0.005 | 0.014 ± 0.008  | 0.029 ± 0.015         |                        |
| OULAD                                                              | Adversarial  |     20 | 0.822 ± 0.002 | 0.838 ± 0.010 | 0.124 ± 0.008  | 0.192 ± 0.010         |                        |
| xAPI                                                               | Baseline     |     20 | 0.909 ± 0.025 | 0.937 ± 0.030 | 0.060 ± 0.056  | n/a (no SES)          | —                      |
| xAPI                                                               | Reweighing   |     20 | 0.906 ± 0.018 | 0.937 ± 0.026 | 0.060 ± 0.044  | n/a (no SES)          | p = 0.858 (Holm 1.000) |
| xAPI                                                               | Thresholding |     20 | 0.883 ± 0.038 | 0.915 ± 0.053 | 0.096 ± 0.078  | n/a (no SES)          | p = 0.074 (Holm 0.221) |
| xAPI                                                               | Adversarial  |     20 | 0.919 ± 0.026 | 0.937 ± 0.036 | 0.062 ± 0.059  | n/a (no SES)          | p = 1.000 (Holm 1.000) |
| UCI: 18 design conditions × 20 splits (360 evaluations per method) | Baseline     |    360 | 0.752 ± 0.163 | 0.749 ± 0.202 | 0.107 ± 0.101  | 0.318 ± 0.193         |                        |
| UCI: 18 design conditions × 20 splits (360 evaluations per method) | Reweighing   |    360 | 0.751 ± 0.163 | 0.751 ± 0.206 | 0.109 ± 0.101  | 0.305 ± 0.186         |                        |
| UCI: 18 design conditions × 20 splits (360 evaluations per method) | Thresholding |    360 | 0.709 ± 0.144 | 0.703 ± 0.293 | 0.093 ± 0.097  | 0.257 ± 0.196         |                        |
| UCI: 18 design conditions × 20 splits (360 evaluations per method) | Adversarial  |    360 | 0.755 ± 0.163 | 0.756 ± 0.301 | 0.085 ± 0.090  | 0.226 ± 0.193         |                        |

OULAD: student-disjoint split (seed 42); Baseline and Reweighing are single runs, Thresholding = 20 randomised-predict seeds, Adversarial = 20 retraining seeds (mean ± SD). xAPI: mean ± SD over 20 independent splits; paired Wilcoxon vs Baseline. UCI: mean ± SD over 20 splits × 18 design conditions.
