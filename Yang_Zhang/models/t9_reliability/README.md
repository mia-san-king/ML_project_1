# T9: T5 location with an estimated error in kilometres

T9 returns the official Gao T5 location and scores its reliability with the refitted T8 error head. T5 compares each query with 50 distinct training-photo candidates. The head reads 14 features describing the winning match, the scores of its competitors and their geographic spread. It estimates mean great-circle distance to the true location in kilometres. For a limited review budget, return photos in ascending estimated-error order. Break ties by increasing photo ID.

## Predict a photo

Use a raw 768-dimensional image feature from Gao’s fine-tuned CLIP ViT-L/14 vision encoder (v2B), the official T5 checkpoint, its matching reference gallery, and the refitted T8 weights. The T5 image and location networks were trained using the frozen Gao features. Both date endpoints are optional.

```sh
python -m models.t9_reliability.predict_photo \
  --feature photo.npy --t5-model /path/to/official/experts/T5.pt \
  --gallery /path/to/official/experts/t5_gallery.npz \
  --t9-model /path/to/refitted/T9.pt --date-min 1930 --date-max 1940
```

The result contains `neighbor_id`, `lat_pred`, `lon_pred`, and `expected_error_km`. The checkpoint called `T9.pt` here contains the refitted T8 regression head. The separate T5 checkpoint and gallery supply the predicted coordinate. The official refit head SHA-256 is `c4bbfb96771a74c65e202873e9c7c59cae82bf0561f3877171dfafb46df87d55`.

## Reproduce the development features

To reproduce the covered-region development table, set `BASE` to the December 7 Gao T7 run containing `dataset` and `folds/official.csv.gz`, `CANTONS` to the corresponding whole-canton T7 run, and `RUN` to a new output directory. Run from the repository root.

```sh
python -m models.t9_reliability.eligibility \
  --dataset "$BASE/dataset" --official-split "$BASE/folds/official.csv.gz" \
  --canton-splits "$CANTONS/splits" --output "$RUN/eligible.parquet"

python -m models.t9_reliability.prepare \
  --data-root "$BASE/dataset" --official-split "$BASE/folds/official.csv.gz" \
  --canton-root "$CANTONS" --eligible "$RUN/eligible.parquet" \
  --output "$RUN/development" --device cuda
```

Each eligible photo is a real validation photo scored by the fixed T5 expert trained and tuned outside its canton. Retrieval uses the official gallery of training references, including nearby photos and their diffusion variants grouped by original. The audit uses archive identifiers and URLs, exact embedding matches, and cosine similarity of at least 0.999 in the frozen Gao features to group related records. It removes query families linked to external rows and keeps one development photo per remaining family. Different crops or separately catalogued photos can escape these checks. The historical Gao encoder used the original validation set during checkpoint selection.

## Train or evaluate

Use the development table from the preceding steps to refit the regression head. The selected epoch is chosen on held-out geographic blocks using the mean of the 5 km hit rates at 1% and 5% coverage.

```sh
python -m models.t9_reliability.experiment \
  --development "$RUN/development/development.parquet" \
  --official data/runs/2026-12-09-t8/predictions.parquet \
  --output /path/to/new-training-results
```

To score the official pool using the published experiment’s exact fitted weights, use the checkpoint entry point.

```sh
python -m models.t9_reliability.experiment \
  --checkpoint /path/to/refitted/T9.pt \
  --official data/runs/2026-12-09-t8/predictions.parquet \
  --output /path/to/new-evaluation
```

On 64,009 official photos, the first 640 yielded 194 predictions within 5 km, and the first 3,200 yielded 675. [Evaluation report](../../report/experiments/2026-12-09-t9/results.md)
