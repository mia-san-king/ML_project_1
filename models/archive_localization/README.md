# Catalogue-based interpolation with TAR fallback (CBI + TAR)

## Report release, 16 December 2026

The fitted model is a [table of 36 validation rules](release/validation_fitted_rules.csv), one per eligible collection and view type. Each rule limits the catalogue gap and distance between anchors. Some also limit the disagreement between two route extrapolations. We use [TAR](../t5_reranker/) for the 30,970 queries for which no rule produced a position. See the [56,674-photo evaluation](../../results/photo_random_v2/archive_localization/).

From this directory, run the following command with your private catalogue. Training anchors need `id,collection_id,original_id,x,y` with LV95 metres and queries need `id,collection_id,original_id,view_type`. Use `unknown` for missing view types. Keep the same collection ID type in both files and preserve leading zeros in catalogue numbers.

```sh
python archive_localization.py interpolate train_anchors.csv query_catalog.csv accepted.csv --rules release/validation_fitted_rules.csv
```

Only accepted IDs appear in the output. Join them to TAR predictions by ID to obtain the full set. The legacy `--frozen-rules` switch selects the original blockwise rules.

## Earlier experiments

Run from this directory. Coordinates are EPSG:2056 (metres).

```bash
# station pooling (metadata: id,split,collection_id,view_type,title,date_shot_min,date_shot_max;
# NPZ: ids [N], scores [N,C], candidate_xy [C,2])
python archive_localization.py pool metadata.csv station_arrays.npz pooled.csv
python archive_localization.py pool metadata.csv retrieval_arrays.npz pooled_score.csv --kind score

# catalogue interpolation (anchors: id,collection_id,original_id,x,y; queries: id,collection_id,original_id[,view_type])
python archive_localization.py interpolate train_anchors.csv query_catalog.csv predictions.csv
python archive_localization.py interpolate train_anchors.csv query_catalog.csv strict.csv --frozen-rules

# frame ablation with GeoCLIP (queries: path,split,station[,x,y]; grid: latitude,longitude,x,y)
python archive_localization.py frame frame_queries.csv geo_grid.csv frame_results.csv --mask training_frame_mask.png --hub-model VicenteVivanco/geoclip-geolocation
```

Interpolation outputs only queries that have valid anchors, so compute coverage against the full query file. The original experiments are in `notebooks/` (v31 sequence, v39 station pooling, v44 multi-view gallery, v50 frame intervention).

## Refit the report model

Run from the repository root. Use the same verified cohort file and metadata as TAR. Set `T5` to the directory holding its test predictions. Station pooling below is an optional earlier experiment and is separate from the report results. Catalogue interpolation fits its acceptance rules on validation records and uses training anchors. Station pooling uses the V7 grid probabilities saved by the geographic-prior experiment. The report for each method gives eligible-query coverage and errors. Passing full-cohort fallback predictions also produces a score for all test photos.

```sh
AVAILABILITY=datasets/photo_random_v2/availability.csv.gz
python -m scripts.photo_random.archive_refit interpolate --split-csv datasets/photo_random_v1/main.csv.gz --availability "$AVAILABILITY" --metadata "$METADATA" --output-dir "$OUT/catalogue" --fallback-predictions "$T5/test_predictions.parquet"
python -m scripts.photo_random.archive_refit pool --split-csv datasets/photo_random_v1/main.csv.gz --availability "$AVAILABILITY" --metadata "$METADATA" --output-dir "$OUT/station" --val-scores "$OUT/geo/val_station_scores.npz" --test-scores "$OUT/geo/test_station_scores.npz" --fallback-predictions "$OUT/geo/test_v10.csv.gz"
```
