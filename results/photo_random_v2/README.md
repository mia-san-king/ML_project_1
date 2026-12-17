# Photo-random evaluation for the report

All three methods use the [same split](../../datasets/photo_random_v2/). Of 283,358 real photos, 198,338 are training references, 28,346 are for validation and 56,674 are for testing. We measure Euclidean distance between the predicted and recorded camera positions in Swiss LV95 coordinates. The last column counts errors strictly below 25 km.

| Method | Mean (km) | Median (km) | Below 25 km |
| --- | ---: | ---: | ---: |
| [Time-Aware Retrieval (TAR)](t5_reranker/) | 14.47 | 1.10 | 48,006 (84.71%) |
| [Geographic Prior Fusion with Local Geometric Verification (GPF + LGV)](geo_prior_fusion/) | 14.60 | **0.79** | 48,109 (84.89%) |
| [Catalogue-Based Interpolation with TAR fallback (CBI + TAR)](archive_localization/) | **10.94** | 0.85 | **50,339 (88.82%)** |

## Which photos are being compared?

[The comparison file](comparison.json) separates the full test set (`all`) into the 54,100 photos also scored in [the first random experiment](../photo_random_v1/) (`common`) and the 2,574 newly included test photos (`new_buffer`). The three methods in both subsets use the new fit. Only `old_TAR` reports the earlier fit. The split assignment stayed fixed while the set of photos with usable features grew. The original run receipts record the hashes of that assignment and the availability audit separately. To compare the released lists, use the per-split SHA-256 hashes of the sorted photo IDs encoded as little-endian signed 64-bit integers.

A different comparison in the discussion uses the [12,807 test photos shared with the blockwise experiment](paired_gallery.json). TAR always returns a training location, so its error cannot be smaller than the distance to the closest training location. We calculated this lower bound after prediction.

| Training gallery | Median distance to nearest reference (km) | Median TAR error (km) |
| --- | ---: | ---: |
| [Blockwise](../geographic_v1/) | 3.32 | 35.71 |
| Random | 0.069 | 1.14 |

All 2,595 shared Ticino photos had a training location less than 5 km away in the random split. None did in the blockwise split. Encoder training and augmentation also differed between the two experiments.
