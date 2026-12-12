# Archive localization on the photo-random split

Catalogue interpolation (V31) placed 23,373 of its 24,473 accepted test photos within 5 km of their recorded camera positions. It covered 45.24% of the 54,100 test photos. Using the existing T5 prediction for the other 29,627 photos reduced the overall mean error from 14.57 to 11.05 km and the median from 1.10 to 0.85 km.

| Prediction and evaluation cohort | Photos scored | Mean error (km) | Median error (km) | Within 5 km (≤) | Below 25 km (<) |
| --- | ---: | ---: | ---: | ---: | ---: |
| T5 on all test photos | 54,100 | 14.57 | 1.10 | 68.91% | 84.60% |
| Catalogue interpolation with T5 fallback on all test photos | 54,100 | 11.05 | 0.85 | 76.82% | 88.72% |
| Catalogue interpolation on accepted photos | 24,473 | 1.62 | 0.51 | 95.51% | 99.34% |
| T5 on the same accepted photos | 24,473 | 9.40 | 0.62 | 78.02% | 90.24% |

The method interpolates between the locations of two training photos whose catalogue numbers bracket the query in the same series. The experiment used 188,794 real training photos as potential anchors. Using 26,952 validation photos, it fitted acceptance rules for 36 collection and view-type combinations. Each rule required at least 30 validation examples and a one-sided 90% Wilson lower bound of at least 90% for precision within 5 km. We then froze the rules and scored the test predictions using Euclidean distances in the Swiss LV95 projection.

We independently reproduced the catalogue results on a Mac CPU and checked each test photo against the frozen T5 predictions. The station-pooling experiment (V39) awaits validation and test grid scores from the separate geographic model run on Windows. Counts, exact metrics and input fingerprints are in the [aggregate results](interpolate_report.json). The earlier spatial-split experiment has its own [results directory](../../geographic_v1/archive_localization/).
