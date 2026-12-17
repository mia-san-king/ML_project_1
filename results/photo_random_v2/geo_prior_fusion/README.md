# Geographic prior fusion and local geometric verification

The [grid model](geo_config.json) used the same fine-tuned CLIP features as TAR. [Epoch 16 of 20](v7_history.json) had the lowest validation median for the grid task (5.22 km). For geographic prior fusion (GPF, V10), we used 19,825 validation photos to choose a variable weight and 8,521 to compare it with a fixed one. The median fell by 0.81%, below the required 1%, so we [kept the weight at 0.25](v10_selection.json). [Validation metrics](val_v10_metrics.json)

| Method | Photos | Mean (km) | Median (km) | Below 25 km |
| --- | ---: | ---: | ---: | ---: |
| [GPF alone](test_v10_metrics.json) | 56,674 | 14.64 | 0.82 | 48,088 |
| [GPF + LGV](v22_report.json) | 56,674 | 14.60 | 0.79 | 48,109 |

Local geometric verification (LGV, V22) checked 11,263 queries whose best visual similarity reached the 80th validation percentile (about 0.7548). We calibrated the [geometric threshold](v22_selection.json) on 3,072 validation photos, targeting 90% precision within 5 km. The selected threshold was about 0.00543.

Checking the GPF winner alone accepted 7,762 queries. Checking the top three visual matches as well accepted 8,489 (14.98% of the test set), of which 8,485 were within 5 km. Each policy accepted four predictions farther than 5 km away. For the remaining 48,185 queries under the second policy, we retained the GPF position.

## Selecting photos for review

We ranked queries by their best positive geometric score before applying the acceptance threshold, breaking ties by ascending photo ID. The percentages refer to all 56,674 test photos. Errors in this table are in metres.

| Selection | Photos | Mean (m) | Median (m) | Within 5 km |
| --- | ---: | ---: | ---: | ---: |
| Top 1% | 567 | 112 | 51 | 566 |
| Top 5% | 2,834 | 149 | 98 | 2,832 |

In [the evaluation file](v22_report.json), see `full_gpf_lgv` for the combined result, `operating_points` for the check policies at 5 km and 0.90 precision, and `top_positive_geometry.best_verified` for the ranked subsets.
