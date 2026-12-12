# Geographic prior fusion on the geographic benchmark

V10 produced one prediction per test photo. Its selected adaptive policy achieved a mean error of 42.34 km and a median of 22.56 km on the 47,593 regular test photos, with 52.55% within 25 km. The table also includes Bern (3,377) and Ticino (13,039). [V10 results and visual-only controls](test_metrics.csv)

V22 verified a subset of candidates. Its `best_verified` policy accepted 27 of 2,048 sampled regular test queries. Of the 27 accepted, 26 were within 5 km. This corresponds to 1.32% coverage and 96.30% precision among accepted queries. It accepted zero of 3,377 Bern queries and zero of 2,048 sampled Ticino queries. The 3,072 calibration photos are reported separately. [V22 counts by cohort and threshold](acceptance.csv)
