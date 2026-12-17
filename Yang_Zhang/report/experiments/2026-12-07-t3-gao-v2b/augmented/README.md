# T3 and T7 on the augmented reference gallery

Both Gao models used the same 176,308 original training photos and 8,192 synthetic variants. Each row below compares the same official test photos. The pooled median uses all 64,009 individual errors.

| Test split | Photos | Original CLIP T3 median (km) | Gao T3 median (km) | Gao T7 median (km) | Gao T3 within 25 km | Gao T7 within 25 km |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular | 47,593 | 29.43 | 22.59 | 33.57 | 52.70% | 40.00% |
| Bern | 3,377 | 93.60 | 93.46 | 70.14 | 7.94% | 11.40% |
| Ticino | 13,039 | 84.28 | 79.76 | 62.76 | 3.97% | 12.30% |
| Pooled | 64,009 | 44.71 | 37.60 | 41.47 | 40.41% | 32.85% |

The Gao T3 uses the T0 checkpoint and training-photo embeddings from the official T7 run. It keeps the top 50 distinct parent photos after scoring each original and its available variant, then applies the capture-year penalty. Replaying retrieval on the 29,529 validation photos reproduced the entire archived validation curve and the selected coefficient of 1.0.

The November 22 frozen-CLIP baseline used exhaustive CPU retrieval. The Gao comparison used exhaustive GPU retrieval with TF32 disabled. Both implementations use full-precision cosine scores and the same parent grouping and tie-breaking rules.

See the [paired T3 results](verified_paired.json), [per-photo T3 and T7 comparison](t7_comparison.json) and [validation replay receipt](summary.json).
