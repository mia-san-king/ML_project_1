# T8 error estimates for frozen Gao T5

T8 predicts an expected great-circle error in kilometres for each T5 location. The frozen T5 coordinates and reference photograph are returned alongside the estimate.

The 24 development cantons supplied 170,443 out-of-fold T5 errors. Four complete cantons with 12,448 photos were used to select training duration. The selected 2 epochs were then fitted on all 24. Each exclusion used a 10 km buffer. The primary baseline reports the mean development error for every photo. The T7 comparison uses the whole-canton T7 estimate for the same T5 prediction and can also see the T4 result.

| Test | Photos | Observed T5 mean km | T8 mean estimate km | T8 MAE km | T8 RMSE km | Constant-mean RMSE km | T7 RMSE km | Spearman r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All official tests | 64,009 | 53.18 | 78.16 | 46.88 | 55.36 | 57.91 | 62.60 | 0.319 |
| Regular | 47,593 | 39.99 | 75.25 | 49.96 | 58.22 | 61.70 | 66.80 | 0.259 |
| Bern city | 3,377 | 81.57 | 76.16 | 30.35 | 35.81 | 33.34 | 38.22 | 0.308 |
| Ticino | 13,039 | 94.00 | 89.28 | 39.89 | 48.37 | 47.71 | 50.74 | 0.230 |
| Reserved Graubünden | 23,057 | 142.56 | 73.69 | 76.87 | 87.19 | 82.43 | 86.01 | 0.169 |

## Calibration

Official test photos are split into five equal-frequency groups by predicted error. Each row compares the average estimate with the mean error actually incurred by T5.

| Predicted risk group | Photos | Mean predicted km | Mean observed km |
|---|---:|---:|---:|
| 1 | 12,802 | 49.76 | 30.71 |
| 2 | 12,802 | 59.40 | 42.63 |
| 3 | 12,801 | 69.53 | 52.00 |
| 4 | 12,802 | 86.27 | 62.19 |
| 5 | 12,802 | 125.83 | 78.39 |

## Reproduction

The Windows 5070 project provided the archived T5 winners and the per-fold T0 projection weights. The Mac replayed the 50 visual candidates, fitted T8 on CPU and independently checked the checkpoint on 87,066 held-out photos. On all 64,009 official photos, the chosen reference IDs and their GPS coordinates exactly matched the previous Gao experiment. Graubünden was excluded from all downstream fits. Its images may have appeared in the earlier Gao encoder training. Scores on these official splits had been seen in previous experiments.

The numerical report includes the development-only source hashes, held-out metrics, model inputs, global constant baselines and T7 comparisons. [Report](summary.json) · [Independent verification](verification.json) · [Training and inference](../../../models/t8_error/README.md)
