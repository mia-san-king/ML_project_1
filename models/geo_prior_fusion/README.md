# Geographic prior fusion (V10 / V22)

`geo_prior_matching.py` runs the frozen V10 ranking and V22 verification on local CSV/NPZ files. Coordinates are EPSG:2056 (metres). Run from this directory.

```bash
python geo_prior_matching.py pack query_ids.csv CACHE queries.npz
python geo_prior_matching.py pack references.csv CACHE references.npz --reference
python geo_prior_matching.py rank queries.npz references.npz v7_gallery.npz ranking.csv --checkpoint v7_reference.pt
python geo_prior_matching.py verify ranking.csv query_images.csv reference_images.csv verified.csv --pairs pairs.csv
```

`CACHE` is the v2B feature cache directory. `v7_gallery.npz` and `v7_reference.pt` come from a V10 run directory. `references.csv` has columns `id,x,y`; image tables have `id,path` (references also `x,y`). `rank --weight 0` gives visual-only retrieval. `v10_selection.json` and `v22_selection.json` hold the frozen prior weights and thresholds.

Training notebooks in `notebooks/`: v5 (grid and gallery) → v7 (position model) → v10 (adaptive fusion) → v22 (local verification). v59 is a cross-station verification control.
