# Screening the refitted T5 with T9

T5 chooses a training photograph and returns its camera coordinates. T9 keeps those coordinates and estimates the location error in kilometres from the scores and spatial distribution of T5's 50 candidates. On the same 54,100 real test photos, every T9 prediction matched the saved T5 reference ID and coordinates.

| Photos kept | Photos | Mean actual error (km) | Median actual error (km) |
|---|---:|---:|---:|
| Full test set | 54,100 | 14.5667 | 1.0950 |
| Lowest 1% by estimated error | 541 | 0.2642 | 0.1497 |
| Lowest 5% by estimated error | 2,705 | 0.3167 | 0.1754 |

Across the full set, 45,767 predictions (84.60%) had an error strictly below 25 km. We sorted by the model's estimated error, breaking ties by photo ID, then measured actual errors using Euclidean distances between camera coordinates in Swiss LV95. [Test scores](report_metrics.json)

## Training the error head

We kept the T5 weights and its gallery of 188,794 real training photos fixed. We used its predictions on 26,952 validation photos to fit a regression head from scratch. The head uses 14 features, two hidden layers of 32 and 16 units, and a squared-error loss. It learns the actual LV95 distance of each development prediction. CLIP checkpoint selection and T5 reranker tuning had also used these validation photos.

To choose a training duration, we held out geographic blocks containing 5,414 of the validation photos and trained on the other 21,538, keeping known source families together. We tried 4, 12 and 30 epochs. For each duration we averaged the two actual mean errors at 1% and 5% coverage on the held-out blocks. Four epochs gave the lowest value, 0.3001 km. We fitted the final head for four epochs on all 26,952 validation photos, froze it and evaluated it on the test set. [Training record and model fingerprints](summary.json)

## Coverage of the reference gallery

This experiment evaluates retrieval from a collection with previously located photos. Distinct photos of the same place can appear in training and testing. The nearest training camera position was within 1 km for 53,892 of 54,100 test photos. Its median distance was 74 m. This is the distance attainable if the correct nearest reference were known. The median distance to the reference T5 actually chose was 1.095 km.

For the same 9,521 photos that appeared in both the old regular test split and the new test split, the median distance to the nearest training reference was 2.402 km in the old spatial split and 0.078 km in the new split. This comparison measures the change in gallery coverage. The run used zero diffusion-generated photos. [Gallery counts and distances](t5_gallery_coverage.json)

## Reproduction

From the repository root, set `RUN` to the private directory containing the frozen CLIP feature cache, T5 bundle, split, image availability and metadata. The first command regenerates inference diagnostics and verifies every test winner. The second fits the head and writes its test scores under `run/t9/T9`.

```sh
python -m scripts.photo_random.prepare_t9 \
  --data-root "$RUN/dataset" --split-csv "$RUN/inputs/main.csv.gz" \
  --t5-dir "$RUN/run/t5/T5" --output-dir "$RUN/run/t9_inputs" --device cuda
python -m scripts.photo_random.train_t9 \
  --diagnostics "$RUN/run/t9_inputs" --split-csv "$RUN/inputs/main.csv.gz" \
  --availability "$RUN/inputs/cohort/availability.csv.gz" --metadata "$RUN/inputs/smapshot.parquet" \
  --t5-dir "$RUN/run/t5/T5" --output "$RUN/run/t9/T9" --device cpu
```
