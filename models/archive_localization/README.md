# Archive-assisted localization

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

## Photo-random refit

Run from the repository root. Use the same verified cohort file and metadata as T5. Catalogue interpolation fits its acceptance rules on validation records and uses training anchors. Station pooling uses the V7 grid probabilities saved by the geographic-prior experiment. The report for each method gives eligible-query coverage and errors. Passing full-cohort fallback predictions also produces a score for all test photos.

```sh
python -m scripts.photo_random.archive_refit interpolate --split-csv datasets/photo_random_v1/main.csv.gz --availability "$AVAILABILITY" --metadata "$METADATA" --output-dir "$OUT/catalogue" --fallback-predictions "$T5/test_predictions.parquet"
python -m scripts.photo_random.archive_refit pool --split-csv datasets/photo_random_v1/main.csv.gz --availability "$AVAILABILITY" --metadata "$METADATA" --output-dir "$OUT/station" --val-scores "$OUT/geo/val_station_scores.npz" --test-scores "$OUT/geo/test_station_scores.npz" --fallback-predictions "$OUT/geo/test_v10.csv.gz"
```
