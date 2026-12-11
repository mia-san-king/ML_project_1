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
