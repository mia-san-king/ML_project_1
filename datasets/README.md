# Evaluation datasets

Both benchmarks use historical photographs from SMAPshot. Each manifest assigns a photo ID to a split. The same photo can have different roles across the two benchmarks.

| Split | Unit of assignment | Test set |
| --- | --- | --- |
| [Geographic](geographic_v1/main.csv.gz) | Geographic blocks, with separate regional holdouts | Regular test, Bern and Ticino, reported separately |
| [Photo-random](photo_random_v1/main.csv.gz) | Randomly assigned groups of related source records | One Swiss-wide test cohort of 54,100 available real photos |

The photo-random experiment uses 188,794 real training and 26,952 real validation photographs. Use rows with positive IDs and verified features for the published cohort. The [split summary](photo_random_v1/summary.json) also counts records outside that cohort. Photos, model weights and feature matrices are stored privately. The same compressed manifests remain under `data/splits/` for existing training commands.
