# Evaluation results

| Evaluation split | T5 | Geographic prior fusion | Archive-assisted localization |
| --- | --- | --- | --- |
| Geographic | [T5](geographic_v1/t5_reranker/) | [V10 and V22](geographic_v1/geo_prior_fusion/) | [Archive](geographic_v1/archive_localization/) |
| Photo-random | [T5](photo_random_v1/t5_reranker/) | [V10 and V22](photo_random_v1/geo_prior_fusion/) | [Archive](photo_random_v1/archive_localization/) |

On the photo-random benchmark, full-cohort results use the 54,100 held-out real photos. Report mean and median LV95 error in km and the fraction strictly below 25 km. For selective predictions, include the number accepted and the number evaluated. The original experiments used their published distance definitions and coverage. Compare any two runs on common held-out photo IDs under one metric when discussing geographic generalization.

The geographic benchmark tables include their evaluated and accepted sample counts. The [source manifest](geographic_v1/sources.json) identifies the original run and SHA-256 for each copied results table.
