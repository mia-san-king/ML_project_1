# Evaluation datasets

Use [photo_random_v2/main.csv.gz](photo_random_v2/main.csv.gz) for the numbers in the report. The three sets contain only real photos. Join on SMAPshot `id`. Use `split` for this experiment and `previous_split` only for the blockwise comparison.

| Experiment | Training | Validation | Test | Purpose |
| --- | ---: | ---: | ---: | --- |
| [Random v2](photo_random_v2/) | 198,338 | 28,346 | 56,674 | Report and current model release |
| [Random v1](photo_random_v1/) | 188,794 | 26,952 | 54,100 | Earlier experiment on the same group assignment |
| [Blockwise](geographic_v1/) | By block | By block | Regular blocks, Bern, Ticino | Geographic coverage comparison |

The [v1 assignment](photo_random_v1/main.csv.gz) includes unavailable records and synthetic variants. Its original cache flags describe v1 only. Use [the v2 availability file](photo_random_v2/availability.csv.gz) alongside the v1 assignment for training scripts that require both files. The [v2 summary](photo_random_v2/summary.json) records the exact membership of each split by SHA-256. The copies under `data/splits/` retain their original names and contents for legacy commands.

The [evaluation results](../results/) are grouped by experiment. The repository distributes the model weights and TAR inference index. Original photographs and the full training cache are private.
