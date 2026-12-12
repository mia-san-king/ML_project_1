# Geographic prior fusion on the photo-random split

V10 selected an individual training reference for all 54,100 test photos. The mean LV95 error was **15.04 km** and the median was **0.82 km**. A total of **45,647 (84.38%)** were strictly below 25 km and **37,906 (70.07%)** were within 5 km. On the same photos, T5 had a mean of 14.57 km, a median of 1.10 km and 45,767 predictions below 25 km. [V10 test metrics](test_v10_metrics.json) · [T5 test metrics](../t5_reranker/report_metrics.json)

The grid-position model used the newly fine-tuned CLIP features and 188,794 real training photos. Of the 20 epochs, the final epoch gave the lowest validation grid median, 5.24 km. Validation for V10 policy selection used 18,830 photos for tuning and 8,122 for checking the proposed change. The selected policy used a constant prior weight of 0.25. The final V10 validation median was 0.81 km. [Grid training history](v7_history.json) · [V10 policy selection](v10_selection.json) · [V10 validation metrics](val_v10_metrics.json)

## Local verification (V22)

V22 screened all 54,100 photo queries using the visual-similarity threshold chosen on validation. It performed geometry checks for 10,726 queries and accepted 8,145 of the 54,100 test queries (15.06% coverage). 8,141 of those 8,145 locations were within 5 km (99.95% precision among accepted queries). The deployed operating point targeted 90% validation precision at 5 km. Its threshold was fitted on 3,072 validation queries and frozen before test evaluation.

| Prediction and evaluation cohort | Photos scored | Mean km | Median km | Within 5 km (≤) | Below 25 km (<) |
| --- | ---: | ---: | ---: | ---: | ---: |
| V22, accepted queries only | 8,145 | 0.234 | 0.154 | 8,141 | 8,145 |
| V10, full test cohort | 54,100 | 15.04 | 0.82 | 37,906 | 45,647 |
| Derived V22 with V10 fallback, full test cohort | 54,100 | 15.00 | 0.80 | 37,958 | 45,660 |

V22 abstained on 45,955 queries. The separately calculated full-cohort row uses V10's recorded coordinates for those queries. The following selections rank all positive geometry scores before thresholding, breaking ties by ascending photo ID. The requested fractions are relative to the full test cohort, so 1% corresponds to 541 photos and 5% to 2,705.

| Ranked selection | Photos scored | Mean km | Median km | Within 5 km (≤) | Below 25 km (<) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Top 1% by positive geometry score | 541 | 0.100 | 0.055 | 541 | 541 |
| Top 5% by positive geometry score | 2,705 | 0.150 | 0.100 | 2,704 | 2,705 |

[Verified test results](v22_report.json) · [Validation thresholds](v22_selection.json) · [Original geographic benchmark](../../geographic_v1/geo_prior_fusion/)
