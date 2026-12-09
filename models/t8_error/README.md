# T8 expected localization error

T8 returns the frozen Gao T5 prediction and its estimated great-circle error in kilometres. A 32–16 hidden-unit MLP receives the winning reference's coordinates, visual rank, T3 score and T1 score, plus nine statistics of the 50 unique candidate photographs. These include visual score margins, distances to the winning reference and the fractions of candidates within 5 and 25 km. The single-photo entry point computes the T5 shortlist once.

Run from the repository root with a 768-dimensional Gao v2B query feature and the matching official T5 gallery and checkpoint. Dates are optional.

```sh
python -m models.t8_error.predict_photo --feature photo.npy --date-min 1930 --date-max 1940 --t5-model /path/to/official/experts/T5.pt --gallery /path/to/official/experts/t5_gallery.npz --t8-model /path/to/results/T8.pt
```

The output contains `neighbor_id`, `lat_pred`, `lon_pred` and `expected_error_km`. The estimate describes the mean error among similar cases. Individual errors can be much larger or smaller.

## Training and evaluation

Use the frozen Gao experiment directories from December 7. `GAO` is the seven-window experiment, `CANTONS` is the whole-canton experiment and `T8` is a new output directory. The first two commands replay saved T5 predictions to collect candidate statistics. The third selects the number of epochs using four complete development cantons, refits on all 24 development cantons and evaluates the three official tests and reserved Graubünden.

```sh
python -m models.t8_error.diagnostics --fold-root "$CANTONS/folds" --data-root "$GAO/dataset" --output "$T8/diagnostics" --device cuda
python -m models.t8_error.diagnostics --fold-root "$GAO/folds" --fold official --data-root "$GAO/dataset" --output "$T8/diagnostics" --device cuda
python -m models.t8_error.experiment --canton-root "$CANTONS" --baseline-root "$GAO" --cache-root "$T8/diagnostics" --output "$T8/results" --device cuda
```

`results/summary.json` reports error-estimation MAE, RMSE, signed bias and calibration by risk group. The checkpoint, learning history and per-photo predictions are saved beside it.
