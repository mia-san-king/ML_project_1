# CS-433 Project 2: Geolocating Swiss historical photographs

Given a historical photograph from [SMAPshot](https://smapshot.heig-vd.ch/), predict where it was taken. This branch holds the three approaches selected for submission.

The [results index](results/) separates the original geographic benchmark from the new photo-random benchmark. The new benchmark compares methods on the same 54,100 held-out real photos. The table identifies the dataset and coverage for each figure.

| Approach | Idea | Result recorded by its author | Code |
| --- | --- | --- | --- |
| **T5 (photo-random refit)** | Use the T0 image tower to retrieve 50 training photos, then rerank with the date and the query-time T1 location score | 54,100 real test photos: mean **14.57 km**, median **1.10 km**, **84.60%** strictly below 25 km (45,767 photos) | [T5 release and asset locations](models/t5_reranker/) |
| **Geographic prior fusion (V10 / V22)** | A probability map over a coordinate grid re-weights visual retrieval (V10); local feature matching with RANSAC then verifies candidates (V22) | Photo-random V10, 54,100 photos: mean 15.04 km, median 0.82 km, 84.38% below 25 km. V22 accepted 8,145/54,100 (15.06% coverage), with 8,141 within 5 km | [models/geo_prior_fusion/](models/geo_prior_fusion/) |
| **Archive-assisted localization** | Pool scores over photos from the same survey station; interpolate between neighbouring catalogue numbers | Photo-random: catalogue interpolation accepted 24,473 photos; with T5 fallback the full-set mean was 11.05 km and median 0.85 km. Station pooling covered 8,010 photos; with V10 fallback the full-set mean was 14.96 km and median 1.36 km | [models/archive_localization/](models/archive_localization/) |

The visual pipelines use CLIP ViT-L/14 with the last two vision blocks fine-tuned. The T5 release uses the encoder selected at epoch 4 on the new split. The photo-random V10 and station-pooling runs use the same refit encoder as T5. The original geographic benchmark experiments used the [original v2B encoder](model_support/clip_v2b_encoder/). Catalogue interpolation uses catalogue numbers and the coordinates of training anchors.

The project report (LaTeX source and compiled PDF) is on the [`report_AI4Science`](https://github.com/mia-san-king/Project_2_AI4Science/tree/report_AI4Science) branch.

## Repository layout

| Folder | Contents |
| --- | --- |
| [datasets](datasets/) | Frozen geographic and grouped random-photo split manifests |
| [models](models/) | The three submitted approaches: T5, geographic prior fusion and archive-assisted localization |
| [results](results/) | Evaluation outputs grouped by dataset and model |
| [model_support](model_support/) | Encoders, GeoCLIP towers and earlier models used by the training pipeline |
| [lib](lib/), [scripts](scripts/) | Shared code and training entry points |
| [doc](doc/), [experiments](experiments/) | Method notes and the dated experiment records |

## Retraining order

1. **T5 data**: use the published photo-random split and its verified real-photo cohort.
2. **T5 encoder**: `scripts/photo_random/train_clip.py` fine-tunes the public CLIP encoder and writes fresh features for the three sets.
3. **T5 training and evaluation**: `scripts/photo_random/train_t5.py` fits T0/T1 and selects reranking weights on validation data. See the [release instructions](models/t5_reranker/README.md) for the exact commands and trained release files.
4. **V10 / V22**: follow the [photo-random refit commands](models/geo_prior_fusion/README.md) to fit the grid model, rank training photos, and verify candidates.
5. **Archive**: fit catalogue rules directly from train anchors and validation labels. For station pooling, use the grid probabilities from step 4. See the [archive commands](models/archive_localization/README.md).

## Before retraining

- Notebooks and some scripts contain absolute DHLab paths (`/rcp-scratch/students/...`) and load earlier run directories.
- Several scripts check SHA-256 digests of the original caches and splits. New data or a new encoder will fail those checks until the expected digests are updated.
- Use Git LFS to download the [trained T5 release](models/t5_reranker/#run-the-trained-model), including the CLIP encoder, reranker and reference index. Training images and full feature caches are stored separately. The original v2B weights are at `/rcp-scratch/students/zhengyan/ml-project2/backups/B_tune2_epoch03_20261122_153732_3b6c23/B_tune2.pt` (SHA-256 `28702f86…`).
- Retraining the new encoder requires the Swiss canton boundaries (`ne_admin1_ch.gpkg`) and the Swiss coordinate grid (`grid_1km.npy`). Single-photo T5 inference uses the selected encoder, T5 checkpoint and its reference gallery.

## Environment

Python dependencies: [requirements-lock.txt](requirements-lock.txt) (Gao T5) and [requirements-geo-archive.txt](requirements-geo-archive.txt) (the other two).

The previous contents of `main` (Project 1) are in the [`project_1/`](https://github.com/mia-san-king/Project_2_AI4Science/tree/other/project_1) folder of the `other` branch.
