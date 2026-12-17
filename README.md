# CS-433 Project 2 — Geolocating historical photographs in Switzerland

Given a historical photograph from [SMAPshot](https://smapshot.heig-vd.ch/), where was the camera? We compare three methods on the same **56,674 real test photos**. This is the 16 December 2026 experiment used in the [report](https://github.com/mia-san-king/Project_2_AI4Science/tree/report_AI4Science/report/manuscript).

## Results on the report split

The paper calls the model stored as `T5` in the code and checkpoints **Time-Aware Retrieval (TAR)**. We measure Euclidean distance between the recorded and predicted camera positions in Swiss LV95 coordinates. The last column uses a strict cutoff.

| Method | Mean error | Median error | Error below 25 km |
| --- | ---: | ---: | ---: |
| [Time-Aware Retrieval (TAR)](models/t5_reranker/) | 14.47 km | 1.10 km | 48,006 (84.71%) |
| [Geographic Prior Fusion with Local Geometric Verification (GPF + LGV)](models/geo_prior_fusion/) | 14.60 km | **0.79 km** | 48,109 (84.89%) |
| [Catalogue-Based Interpolation with TAR fallback (CBI + TAR)](models/archive_localization/) | **10.94 km** | 0.85 km | **50,339 (88.82%)** |

TAR reranks 50 visually similar training photos using dates and locations. GPF uses a geographic prior to rank references. LGV checks matching image details and keeps the GPF position if verification fails. CBI uses neighbouring catalogue numbers when its validation rules allow interpolation, and TAR for the remaining photos.

If an archive can review only a few predictions, we rank photos by geometric match score. Among the top 1% (567 photos), the median error is 51 m and 566 are within 5 km. For the top 5% (2,834 photos), the median is 98 m and 2,832 are within 5 km. [Detailed results and comparisons](results/photo_random_v2/)

## Which photos did we use?

The [report dataset](datasets/photo_random_v2/) has **198,338 training**, **28,346 validation** and **56,674 test** photos. We kept the original group assignments and added 13,512 previously unavailable photos from the blockwise buffers, including 2,574 test photos. This accounts for the difference from the [earlier random experiment](results/photo_random_v1/) with 54,100 test photos. The [blockwise results](results/geographic_v1/) still cover the regular test blocks, Bern and Ticino separately.

## Run a prediction

Install Git LFS and the [TAR dependencies](requirements-lock.txt). From the repository root, replace the example path and year with your own.

```sh
git lfs pull --include="models/t5_reranker/release/run/**"
python models/t5_reranker/release/predict_image.py --image /path/to/photo.jpg --year 1871
```

This command runs on CPU with the fine-tuned CLIP ViT-L/14 encoder, the T5 checkpoint and its training reference index. [Check the released files](models/t5_reranker/release/SHA256SUMS) and [verify the split](datasets/photo_random_v2/verify.py) from the repository root.

```sh
python3 datasets/photo_random_v2/verify.py
(cd models/t5_reranker/release && shasum -a 256 -c SHA256SUMS)
```

## Reproduce the experiments

1. Use the [manifest and availability mask](datasets/photo_random_v2/) to identify the real photos. The full set of original images, the private metadata table and the full CLIP feature cache are kept separately.
2. Follow the [TAR instructions](models/t5_reranker/) to refit CLIP, train both retrieval encoders and choose the reranking weights. The published CLIP encoder was selected at epoch 4.
3. Follow the [GPF + LGV instructions](models/geo_prior_fusion/) for the [V7 checkpoint, Swiss grid, fusion and verification settings](models/geo_prior_fusion/release/). Ranking uses 768-dimensional CLIP features. Local verification needs the original images.
4. Use the [catalogue instructions](models/archive_localization/) and [fitted CBI rules](models/archive_localization/release/validation_fitted_rules.csv) with training anchors and catalogue metadata. CBI uses the same TAR release when it abstains.

The [geographic and archive dependencies](requirements-geo-archive.txt) complement the TAR environment. [Scripts](scripts/), [shared utilities](lib/) and [model components](model_support/) support training. [Method notes](doc/) and [dated experiments](experiments/) include earlier configurations and may refer to private lab paths. The [results index](results/) separates the three evaluations.

Project 1 is in the [`project_1` folder on the `other` branch](https://github.com/mia-san-king/Project_2_AI4Science/tree/other/project_1).
