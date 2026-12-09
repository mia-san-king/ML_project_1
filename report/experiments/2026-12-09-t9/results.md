# T9 and matched T8 for screening historical photo locations

The primary endpoint counts official test photos whose T5 coordinates lie within 5 km of the true position when a fixed 1% or 5% of photos are delivered. The 64,009 rows pool the regular test, the Bern city holdout and the Ticino holdout. Scores and photo IDs determine the selection. Ground truth enters only after selection.

| Selected | Method | Photos returned | Hits within 5 km | Hit rate | Median actual T5 distance |
|---:|---|---:|---:|---:|---:|
| 1% | Refitted T8 | 640 | 194 | 30.31% | 10.29 km |
| 1% | T9 | 640 | 121 | 18.91% | 50.48 km |
| 1% | Original T8 | 640 | 153 | 23.91% | 11.35 km |
| 5% | Refitted T8 | 3,200 | 675 | 21.09% | 14.98 km |
| 5% | T9 | 3,200 | 432 | 13.50% | 43.22 km |
| 5% | Original T8 | 3,200 | 646 | 20.19% | 13.13 km |

At 1% coverage, switching from the refitted T8 to T9 gained 99 hits and lost 172, for a net loss of 73. At 5% it gained 299 and lost 542, for a net loss of 243. The corresponding sets shared 60 and 490 photos. The original T8 was trained in the whole-canton exclusion setting. Comparisons between the two refitted heads hold the development data, hidden network architecture, optimizer, candidate epochs, selection criterion and official T5 outputs fixed. Comparing either with the historical T8 also changes the training protocol.

## Development design

The same 25,351 real photos from 38 geographic blocks in 20 cantons supplied 1,512 examples of T5 landing within 5 km. For each photo, the previously trained T5 towers and reranking weights came from the fold that excluded its canton and a 10 km buffer. The retrieval gallery used the 176,308 real official training references, including nearby photos, plus 8,192 variants grouped by original photo. Development and official evaluation use the same 176,308 reference coordinates. The downstream T5 experts used for development differ from the single official T5 expert deployed at test time. The historical Gao encoder used the original validation photos in checkpoint selection. The photo source audit removed relatives found by archive identifiers, original/variant lineage, image URLs and near-identical frozen embeddings. Substantially altered copies may escape this check.

Both heads used the same 14 frozen T5 features, including the winning position and spatial distribution of the top 50 candidates. The refitted T8 estimates mean distance via squared error. T9 estimates the probability of a hit within 5 km via binary cross-entropy. Training duration was selected on eight development blocks (4,969 photos) from the common grid of 4, 12 and 30 epochs using the mean of the two validation hit rates. Full-data fits used 12 epochs for T8 and 30 for T9. The official splits have also been used in earlier project evaluations.

## Geographic concentration

Of the 1,512 development hits, 1,116 were in Zurich canton. On the development validation split, all of the 50 photos ranked highest by T9 were in a single Zurich block. It had 49 hits. At 5% coverage the development hit rate was 228/248. On official tests, T9 placed 134 Bern or Ticino photos in its top 640 and 745 in its top 3,200. In comparison, the refitted T8 selected 38 and 344 from those cohorts. Frozen T5 had zero 5 km hits in either official geographic holdout. Within the regular test cohort, the T9 top-1% list contained 121 hits among 506 regular photos, compared with 194 among 602 for the refitted T8. These are counts from the globally selected lists.

Both heads were trained on the Windows RTX 5070. An independent CPU replay selected identical photo IDs at both coverage levels. A separate recalculation from the original coordinates reproduced all 1,512 development hits. The aggregate machine-readable file includes the development selections, sample counts, checkpoint hashes, per-cohort counts and set overlaps. [Numerical results](summary.json) · [Reproduction and inference](../../../models/t9_reliability/README.md)
