# Archive localization on the photo-random split

Catalogue interpolation (V31) placed 23,373 of its 24,473 accepted test photos within 5 km of their recorded camera positions. It covered 45.24% of the 54,100 test photos. Using the existing T5 prediction for the other 29,627 photos reduced the overall mean error from 14.57 to 11.05 km and the median from 1.10 to 0.85 km.

| Prediction and evaluation cohort | Photos scored | Mean error (km) | Median error (km) | Within 5 km (≤) | Below 25 km (<) |
| --- | ---: | ---: | ---: | ---: | ---: |
| T5 on all test photos | 54,100 | 14.57 | 1.10 | 68.91% | 84.60% |
| Catalogue interpolation with T5 fallback on all test photos | 54,100 | 11.05 | 0.85 | 76.82% | 88.72% |
| Catalogue interpolation on accepted photos | 24,473 | 1.62 | 0.51 | 95.51% | 99.34% |
| T5 on the same accepted photos | 24,473 | 9.40 | 0.62 | 78.02% | 90.24% |

The method interpolates between the locations of two training photos whose catalogue numbers bracket the query in the same series. The experiment used 188,794 real training photos as potential anchors. Using 26,952 validation photos, it fitted acceptance rules for 36 collection and view-type combinations. Each rule required at least 30 validation examples and a one-sided 90% Wilson lower bound of at least 90% for precision within 5 km. We then froze the rules and scored the test predictions using Euclidean distances in the Swiss LV95 projection.

The independent Mac and Windows runs reproduced the same test counts and aggregate metrics for the strict catalogue policy. We checked each Windows prediction against the frozen test coordinates and the saved T5 fallback. [Catalogue metrics](interpolate_report.json)

## Station pooling

The new test split contained 8,010 eligible images (14.81%) from 2,627 station/date groups with at least two photos. The station methods pool V7 grid probabilities from other photos in the same query group. They require those photos to be available together. The individual V7 row scores each photo's grid map on its own; V10 uses each query to retrieve a training reference.

| Evaluation cohort | Method | Photos | Mean km | Median km | Within 5 km (≤) | Below 25 km (<) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Eligible station photos | Individual V7 | 8,010 | 25.33 | 6.01 | 3,481 | 6,104 |
| Eligible station photos | Mean station probability, primary policy | 8,010 | 14.56 | 4.16 | 4,790 | 7,020 |
| Eligible station photos | Mean station log probability, comparison | 8,010 | 10.88 | 3.87 | 5,105 | 7,310 |
| Eligible station photos | V10 retrieval | 8,010 | 15.10 | 0.58 | 5,495 | 6,855 |
| All test photos | V10 retrieval | 54,100 | 15.04 | 0.82 | 37,906 | 45,647 |
| All test photos | Mean station probability with V10 fallback | 54,100 | 14.96 | 1.36 | 37,201 | 45,812 |
| All test photos | Mean station log probability with V10 fallback | 54,100 | 14.41 | 1.36 | 37,516 | 46,102 |

The primary policy uses V10 for the 46,090 queries outside the eligible station groups. Compared with V10 on all test photos, it placed 165 additional photos below 25 km while the median error increased from 0.82 to 1.36 km. [Station metrics, including controls and fallback results](pool_report.json) · [Original geographic benchmark](../../geographic_v1/archive_localization/)
