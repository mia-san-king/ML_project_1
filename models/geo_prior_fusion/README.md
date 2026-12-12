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

## Photo-random refit

Run from the repository root. `DATA` is the private refit dataset with the metadata table and the freshly trained CLIP cache and receipt under `features/`. The training entry point checks the identities of the train, validation and test photos against the T5 release. It trains the V7 position model and chooses the V10 fusion rule on the validation split.

```sh
python scripts/photo_random/run_geo_prior.py --data-root "$DATA" --splits datasets/photo_random_v1/main.csv.gz --out "$OUT/geo" --device cuda
python scripts/photo_random/run_geo_verifier.py --geo-out "$OUT/geo" --out "$OUT/v22" --stage plan --image-root "$IMAGES"
python scripts/photo_random/run_geo_verifier.py --geo-out "$OUT/geo" --out "$OUT/v22" --stage verify --data-root "$DATA" --splits datasets/photo_random_v1/main.csv.gz --image-root "$IMAGES"
```

The plan lists exactly which original photographs the local matcher needs. The verifier calibrates on validation queries. Its test report distinguishes accepted queries from queries retaining the V10 prediction.
