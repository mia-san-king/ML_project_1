# CS-433 Project 2: Geolocating Swiss historical photographs

Given a historical photograph from [SMAPshot](https://smapshot.heig-vd.ch/), predict where it was taken. This branch holds the three approaches selected for submission.

T5 has been retrained on the [grouped random photo split](datasets/photo_random_v1/). The geographic prior and archive results below are from their original evaluation sets. A direct comparison requires evaluating all three approaches on the same real test photos.

| Approach | Idea | Result recorded by its author | Code |
| --- | --- | --- | --- |
| **T5 (photo-random refit)** | Use the T0 image tower to retrieve 50 training photos, then rerank with the date and the query-time T1 location score | 54,100 real test photos: mean **14.57 km**, median **1.10 km**, **84.60%** strictly below 25 km (45,767 photos) | [T5 release and asset locations](models/t5_reranker/) |
| **Geographic prior fusion (V10 / V22)** | A probability map over a coordinate grid re-weights visual retrieval (V10); local feature matching with RANSAC then verifies candidates (V22) | V10, regular test: median 22.56 km, 52.55% within 25 km. V22: 27 of 2,048 sampled photos accepted, 26 of them within 5 km | [models/geo_prior_fusion/](models/geo_prior_fusion/) |
| **Archive-assisted localization** | Pool scores over photos from the same survey station; interpolate between neighbouring catalogue numbers | Station pooling, 9,131 eligible photos: within 25 km 56.58% → 71.27%. Strict catalogue rules: 310 of 321 within 5 km (0.67% coverage) | [models/archive_localization/](models/archive_localization/) |

The visual pipelines use CLIP ViT-L/14 with the last two vision blocks fine-tuned. The T5 release uses the encoder selected at epoch 4 on the new split. The original visual retrieval and station-pooling experiments use the [original v2B encoder](model_support/clip_v2b_encoder/). Catalogue interpolation uses catalogue numbers and the coordinates of training anchors.

## Repository layout

| Folder | Contents |
| --- | --- |
| [datasets](datasets/) | Frozen geographic and grouped random-photo split manifests |
| [models](models/) | The three submitted approaches: T5, geographic prior fusion and archive-assisted localization |
| [results](results/) | Evaluation outputs grouped by dataset and model |
| [model_support](model_support/) | Encoders, GeoCLIP towers and earlier models used by the training pipeline |
| [lib](lib/), [scripts](scripts/) | Shared code and training entry points |
| [doc](doc/), [report](report/) | Method notes and the dated experiment records |

## Retraining order

1. **T5 data**: use the published photo-random split and its verified real-photo cohort.
2. **T5 encoder**: `scripts/photo_random/train_clip.py` fine-tunes the public CLIP encoder and writes fresh features for the three sets.
3. **T5 training and evaluation**: `scripts/photo_random/train_t5.py` fits T0/T1 and selects reranking weights on validation data. See the [release instructions](models/t5_reranker/README.md) for the exact commands and private artefact layout.
4. **V10 / V22**: notebooks v5 (grid) → v7 (position model) → v10 (fusion) → v22 (verification).
5. **Archive**: runs on the scores from step 4; see its README.

## Before retraining

- Notebooks and some scripts contain absolute DHLab paths (`/rcp-scratch/students/...`) and load earlier run directories.
- Several scripts check SHA-256 digests of the original caches and splits. New data or a new encoder will fail those checks until the expected digests are updated.
- Model weights, images and feature caches are not in Git. The original v2B weights are at `/rcp-scratch/students/zhengyan/ml-project2/backups/B_tune2_epoch03_20261122_153732_3b6c23/B_tune2.pt` (SHA-256 `28702f86…`).
- Retraining the new encoder requires the Swiss canton boundaries (`ne_admin1_ch.gpkg`) and the Swiss coordinate grid (`grid_1km.npy`). Single-photo T5 inference uses the selected encoder, T5 checkpoint and its reference gallery.

## Environment

Python dependencies: [requirements-lock.txt](requirements-lock.txt) (Gao T5) and [requirements-geo-archive.txt](requirements-geo-archive.txt) (the other two).

The previous contents of `main` (Project 1) are on the `project_1` branch.
