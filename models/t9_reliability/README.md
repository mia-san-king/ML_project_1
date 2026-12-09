# Screening frozen T5 predictions at 5 km

T9 ranks photos by the estimated probability that the existing Gao T5 location lies within 5 km of the true location. The matched T8 ranks by expected distance in kilometres. Both heads share T5's 14 winner and shortlist features, two hidden layers (32 and 16 units), training rows, optimizer, minibatches and seed. T8 minimizes squared error, and T9 minimizes binary cross-entropy. The target label includes distances equal to 5 km.

The experiment selects each head's training duration on the same development holdout, using the mean of its 5 km hit rates at 1% and 5% coverage. Validation holds out whole spatial blocks and keeps any blocks linked by source families together. Both heads then train on all eligible development photos. Evaluation pools the three official test cohorts, selects the nearest integer number of photos for each requested fraction and breaks score ties by increasing photo ID.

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

Fit the two heads using the resulting `$RUN/development/development.parquet` and the archived official prediction table.

```sh
python -m models.t9_reliability.experiment \
  --development /path/to/development.parquet \
  --official data/runs/2026-12-09-t8/predictions.parquet \
  --output /path/to/new-results
```

The results directory contains the two checkpoints, predictions for all official photos, development holdout predictions and a JSON summary with hit counts, selected-set overlap and median observed error. T9 scores are raw sigmoid probability estimates. The study evaluates their ordering. Probability calibration would require a separate evaluation.

For a new photo, use its 768-dimensional Gao v2B feature and the official T5 checkpoint and matching gallery:

```sh
python -m models.t9_reliability.predict_photo --feature photo.npy \
  --t5-model /path/to/T5.pt --gallery /path/to/t5_gallery.npz \
  --t9-model /path/to/new-results/T9.pt --date-min 1930 --date-max 1940
```

The result includes `neighbor_id`, `lat_pred`, `lon_pred` and `p_within_5km`. Both date endpoints are optional. To score an existing table of T5 winners and shortlist diagnostics in batches:

```python
from models.t9_reliability.experiment import load_t9, probabilities

table["p_within_5km"] = probabilities(load_t9("new-results/T9.pt"), table)
```
