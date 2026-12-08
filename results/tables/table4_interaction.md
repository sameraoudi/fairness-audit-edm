| term             |   beta |   SE (clustered) |   z (clustered) |   p (clustered) | 95% CI (clustered)   |   SE (unclustered) |   p (unclustered) |
|:-----------------|-------:|-----------------:|----------------:|----------------:|:---------------------|-------------------:|------------------:|
| const            |  2.126 |            0.104 |           20.41 |          0      | [1.922, 2.331]       |              0.104 |            0      |
| Female           | -0.555 |            0.139 |           -4    |          0.0001 | [-0.827, -0.283]     |              0.138 |            0.0001 |
| Low_SES          | -0.348 |            0.234 |           -1.49 |          0.1371 | [-0.806, 0.111]      |              0.236 |            0.1409 |
| Female_x_Low_SES | -0.279 |            0.297 |           -0.94 |          0.3468 | [-0.862, 0.303]      |              0.298 |            0.3484 |

OULAD baseline, student-disjoint test fold. Test rows: 4892; with known gender and SES: 4730; actual positives among those (regression N): 2199. Regression N = 2199 actual-positive test rows from 2079 students (clusters = id_student). Standard errors, z, p and CIs are cluster-robust by student (a student can contribute several registrations to the test fold); unclustered SE and p are shown for comparison.
