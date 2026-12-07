| method       |   evaluations |   failed |   threshold_fit_trainval |   collapses_ieod_ge_0_9 |   IEOD_max |   worst_recall |   IEOD_mean |   recall_mean |   runs_with_recall_0 |
|:-------------|--------------:|---------:|-------------------------:|------------------------:|-----------:|---------------:|------------:|--------------:|---------------------:|
| Baseline     |           360 |        0 |                        0 |                       3 |     1      |            0.2 |      0.3177 |        0.7494 |                    0 |
| Reweighing   |           360 |        0 |                        0 |                       2 |     1      |            0.2 |      0.3053 |        0.7505 |                    0 |
| Thresholding |           360 |        0 |                        0 |                       0 |     0.8571 |            0   |      0.2567 |        0.7029 |                   22 |
| Adversarial  |           360 |        0 |                        0 |                       1 |     1      |            0   |      0.2259 |        0.7564 |                   22 |

collapses_ieod_ge_0_9 = runs with IEOD ≥ 0.9; runs_with_recall_0 = runs predicting no passes (IEOD = 0 by construction).
