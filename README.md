# CS-433 Project 2: Geolocating Swiss historical photographs

Given a historical photograph from [SMAPshot](https://smapshot.heig-vd.ch/), predict where it was taken. This branch holds the three approaches selected for submission.

The three were developed separately. **Their evaluation sets and definitions are not yet aligned**, so the numbers below should not be compared as a ranking. A common protocol and retraining are the next step.

| Approach | Idea | Result recorded by its author | Code |
| --- | --- | --- | --- |
| **Gao T5** | Take the 50 nearest training photos with the fine-tuned CLIP features, then re-rank them by capture year and by the location score of the T1 model | Regular test: median 21.09 km, 54.37% within 25 km. All 64,009 official test photos: median 36.24 km, 10.96% within 5 km | [models/t5_reranker/](models/t5_reranker/) |
| **Geographic prior fusion (V10 / V22)** | A probability map over a coordinate grid re-weights visual retrieval (V10); local feature matching with RANSAC then verifies candidates (V22) | V10, regular test: median 22.56 km, 52.55% within 25 km. V22: 27 of 2,048 sampled photos accepted, 26 of them within 5 km | [models/geo_prior_fusion/](models/geo_prior_fusion/) |
| **Archive-assisted localization** | Pool scores over photos from the same survey station; interpolate between neighbouring catalogue numbers | Station pooling, 9,131 eligible photos: within 25 km 56.58% → 71.27%. Strict catalogue rules: 310 of 321 within 5 km (0.67% coverage) | [models/archive_localization/](models/archive_localization/) |

All three use the same image features: CLIP ViT-L/14 with the last two vision blocks fine-tuned (**v2B**), in [models/clip_v2b_encoder/](models/clip_v2b_encoder/).

## Layout

```text
models/
  clip_v2b_encoder/      v2B encoder training and feature cache (shared by all three)
  t5_reranker/           Gao T5: candidates, weight selection, evaluation, single-photo prediction
  geoclip_time/          T0 and T1 towers used by T5, and the T3 retrieval step
  t6_router/             fold runner that fits the official T4/T5 experts (region_experts.py)
  clip_regression/, t7_error_regression/   imported by that runner
  geo_prior_fusion/      V10 retrieval and V22 verification, plus the research notebooks
  archive_localization/  station pooling, catalogue interpolation, frame ablation
lib/                     metadata, splits, geography, features
scripts/                 data download, splits, feature cache, diffusion augmentation
data/splits/main.csv.gz  train / val / test split
data/local_runs/tools/   diffusion generation tools used by the T5 training set
report/experiments/      the official Gao T5 build script and its recorded metrics
```

## Retraining order

1. **Data**: `scripts/fetch_metadata.py`, `download_images.py`, `make_splits.py`, `build_swiss_grid.py`, `cache_features.py`.
2. **Encoder**: `Region_Class_v2.ipynb` trains v2B; `Region_Class_v6_factorial_hierarchy.ipynb` writes the 768-d feature cache.
3. **Gao T5**: add diffusion variants (`scripts/augmentation/`, `data/local_runs/tools/`), build the data view with `report/experiments/2026-12-07-t7-gao-v2b/gao_inputs.py`, then run `run_gao_t7.py --folds official --stage experts` from the same directory.
4. **V10 / V22**: notebooks v5 (grid) → v7 (position model) → v10 (fusion) → v22 (verification).
5. **Archive**: runs on the scores from step 4; see its README.

## Before retraining

- Notebooks and some scripts contain absolute DHLab paths (`/rcp-scratch/students/...`) and load earlier run directories.
- Several scripts check SHA-256 digests of the original caches and splits. New data or a new encoder will fail those checks until the expected digests are updated.
- Model weights, images and feature caches are not in Git. The original v2B weights are at `/rcp-scratch/students/zhengyan/ml-project2/backups/B_tune2_epoch03_20261122_153732_3b6c23/B_tune2.pt` (SHA-256 `28702f86…`).
- The T5 build also needs a Natural Earth country-boundary file (`ne_admin0.gpkg`), which is not included.

## Environment

Python dependencies: [requirements-lock.txt](requirements-lock.txt) (Gao T5) and [requirements-geo-archive.txt](requirements-geo-archive.txt) (the other two).

The previous contents of `main` (Project 1) are on the `project_1` branch.
