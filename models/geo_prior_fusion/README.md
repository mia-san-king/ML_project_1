# Geographic prior fusion and local geometric verification (GPF + LGV)

## Report release, 16 December 2026

The [V7 checkpoint and reference grid](release/) were fitted on 198,338 training photos with the same [CLIP encoder](../t5_reranker/release/run/clip/encoder/) as TAR. The grid contains 1,656 Swiss centres and their coordinate basis. V10 uses a fixed prior weight of 0.25. V22 uses the validation thresholds in the release directory. See the [full and selective results](../../results/photo_random_v2/geo_prior_fusion/).

Run these commands in this model directory. Supply private query and training reference feature archives with `ids` and `features` (768-dimensional CLIP embeddings) and add `xy` (LV95 metres) for references. TAR's 512-dimensional projected index cannot serve as the CLIP feature matrix. For local verification, the CSVs give `id,path` for query images and `id,path,x,y` for training references.

```sh
python geo_prior_matching.py rank queries.npz references.npz release/v7_gallery.npz ranking.csv --checkpoint release/v7_best.pt --selection release/v10_selection.json
python geo_prior_matching.py verify ranking.csv query_images.csv reference_images.csv verified.csv --selection release/v22_selection.json --policy best_verified
```

Use the verified position for accepted IDs and the GPF position from `ranking.csv` for all others. The published release includes the grid model, settings and thresholds. The training image features and original photos are private.

## Earlier blockwise experiment

`geo_prior_matching.py` runs the frozen V10 ranking and V22 verification on local CSV/NPZ files. Coordinates are EPSG:2056 (metres). Run from this directory.

```bash
python geo_prior_matching.py pack query_ids.csv CACHE queries.npz
python geo_prior_matching.py pack references.csv CACHE references.npz --reference
python geo_prior_matching.py rank queries.npz references.npz v7_gallery.npz ranking.csv --checkpoint v7_reference.pt
python geo_prior_matching.py verify ranking.csv query_images.csv reference_images.csv verified.csv --pairs pairs.csv
```

`CACHE` is the v2B feature cache directory. `v7_gallery.npz` and `v7_reference.pt` come from a V10 run directory. `references.csv` has columns `id,x,y`; image tables have `id,path` (references also `x,y`). `rank --weight 0` gives visual-only retrieval. `v10_selection.json` and `v22_selection.json` hold the frozen prior weights and thresholds.

Training notebooks in `notebooks/`: v5 (grid and gallery) → v7 (position model) → v10 (adaptive fusion) → v22 (local verification). v59 is a cross-station verification control.

## Photo-random refit with a published CLIP encoder

Run from the repository root. Set `OUT` to a new run directory and `IMAGES` to the private JPEG root. Repeat `--image-root` for additional roots. `DATA` is the private refit dataset with the metadata table and the CLIP cache and receipt under `features/`. The encoder digest selects either the earlier cohort or the v2 cohort. Both use the frozen v1 assignment, with only the verified IDs present in the cache. A different encoder requires its own evaluation. The training entry point checks the identities of the train, validation and test photos against the T5 release. It trains the V7 position model and chooses the V10 fusion rule on the validation split.

```sh
python scripts/photo_random/run_geo_prior.py --data-root "$DATA" --splits datasets/photo_random_v1/main.csv.gz --out "$OUT/geo" --device cuda
python scripts/photo_random/run_geo_verifier.py --geo-out "$OUT/geo" --out "$OUT/v22" --stage plan --image-root "$IMAGES"
python scripts/photo_random/run_geo_verifier.py --geo-out "$OUT/geo" --out "$OUT/v22" --stage verify --data-root "$DATA" --splits datasets/photo_random_v1/main.csv.gz --image-root "$IMAGES"
```

The plan lists exactly which original photographs the local matcher needs. The verifier calibrates on validation queries. Its test report distinguishes accepted queries from queries retaining the V10 prediction.
