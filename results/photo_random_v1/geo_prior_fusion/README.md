# Geographic prior fusion on the photo-random split

V10 selected an individual training reference for all 54,100 test photos. The mean LV95 error was **15.04 km** and the median was **0.82 km**. A total of **45,647 (84.38%)** were strictly below 25 km and **37,906 (70.07%)** were within 5 km. On the same photos, T5 had a mean of 14.57 km, a median of 1.10 km and 45,767 predictions below 25 km. [V10 test metrics](test_v10_metrics.json) · [T5 test metrics](../t5_reranker/report_metrics.json)

The grid-position model used the newly fine-tuned CLIP features and 188,794 real training photos. Of the 20 epochs, the final epoch gave the lowest validation grid median, 5.24 km. Validation for V10 policy selection used 18,830 photos for tuning and 8,122 for checking the proposed change. The selected policy used a constant prior weight of 0.25. The final V10 validation median was 0.81 km. [Grid training history](v7_history.json) · [V10 policy selection](v10_selection.json) · [V10 validation metrics](val_v10_metrics.json)

V22 local geometry verification is pending on this benchmark. The visual screening step marked 10,726 of the 54,100 test queries for geometry checks. V22 acceptance and precision require the verification outputs. [Original geographic benchmark](../../geographic_v1/geo_prior_fusion/)
