# T3 with Gao’s fine-tuned CLIP

This run repeats the original real-photo T3 experiment with Gao’s v2B image features. The median distance error on the 47,593 regular test photos fell from 29.11 to 21.83 km. Both geographic holdouts still have median errors above 79 km.

| SMAPshot split | Photos | Original T3 median (km) | Gao T3 median (km) | Original within 25 km | Gao within 25 km |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regular test | 47,593 | 29.11 | 21.83 | 45.82% | 53.58% |
| Bern holdout | 3,377 | 93.29 | 93.20 | 6.40% | 7.76% |
| Ticino holdout | 13,039 | 82.19 | 79.76 | 3.36% | 3.40% |
| All three tests pooled by photo | 64,009 | 44.18 | 37.04 | 35.09% | 40.94% |
| Validation | 29,529 | 24.55 | 18.43 | 50.47% | 57.37% |

The gallery contains 176,308 original training photos. Each T3 run learns a T0 projection of its cached 768-dimensional CLIP features to 512 dimensions. At inference, T3 retrieves the 50 training photos that are closest in cosine similarity, then subtracts a penalty based on the difference between the query and reference dates. The output is the coordinate of the winning reference photo. Each run selected a date penalty coefficient of 1.0 using the entire validation split. The Gao run selected the epoch 7 checkpoint from 15 epochs using the historical 256-photo checkpoint selection subset.

We paired the original and Gao predictions by split, query ID and method. Across the three official test splits, 30,485 predictions moved closer to the true position, 25,128 moved farther and 8,396 had the same error within a tolerance of 1e-8 km. The Gao run gained 8,780 hits within 25 km and lost 5,035. In Ticino those counts were 247 and 242, a net gain of five.

The frozen-CLIP control comes from the November 18 real-photo run. Both experiments use the same ordered IDs for training, checkpoint selection, validation and tests. The new projection was trained on an RTX 5070 and the historical control used DHLAB hardware. Both runs used exhaustive CPU retrieval.

The archived [per-split paired metrics](verified_paired.json), [checkpoint training log](T0_train_log.json), [validation gamma sweep](val_gamma_search.json) and [retrieval summary](summary.json) record the full results. The local weights and per-photo predictions are stored under `data/runs/2026-12-07-t3-gao-v2b/`.

The [augmented-gallery comparison](augmented/README.md) evaluates T3 and T7 on the same 8,192 additional training images.
