# T9 screening of Gao T5 locations

T9 returns Gao T5's reference photograph and coordinates, together with the expected great-circle error from the refitted T8 regression head. Sorting by ascending estimated distance prioritizes photos for review. The two stages share a single T5 retrieval.

## Official tests

The 64,009 test photos pool the regular test, the Bern city holdout and the Ticino holdout. The table counts predictions within 5 km of the true coordinate. Photo ID breaks score ties. Selection uses only the model output.

| Output | Photos | Within 5 km | Hit rate | Median actual distance |
|---|---:|---:|---:|---:|
| T5 full pool | 64,009 | 7,014 | 10.96% | 36.24 km |
| T9 lowest estimated error, 1% | 640 | 194 | 30.31% | 10.29 km |
| T9 lowest estimated error, 5% | 3,200 | 675 | 21.09% | 14.98 km |

The 1% shortlist included 602 regular, 10 Bern and 28 Ticino photos. The 5% shortlist included 2,856 regular, 101 Bern and 243 Ticino photos. All 5 km hits came from the regular test. These counts measure the effect of selecting photos. Each selected photo has the same coordinate as the underlying T5 prediction.

## Refitting the T8 head

The development set comprised 25,351 distinct photos from 38 blocks in 20 cantons. It contained 1,512 hits within 5 km. For each query, the T5 towers and reranking coefficients had been trained and selected outside its canton. The gallery used for retrieval contained the 176,308 original official training references and 8,192 variants grouped by original. This allowed nearby, separately sourced photos to serve as references. The data audit grouped original/variant IDs, archive identifiers, URLs, and near-identical frozen image embeddings. Differently cropped or separately catalogued copies can escape this check.

The head learns expected distance by squared-error regression on the 14 T5 match and candidate-distribution features. It was refitted on the RTX 5070 for 12 epochs. That duration was selected from 4, 12 and 30 epochs using the average of the two validation hit rates on 4,969 photos from eight complete geographic blocks. The original Gao image encoder had used the project's validation set for checkpoint selection. The official test splits had been evaluated in earlier project experiments.

The selected weights have SHA-256 `c4bbfb96771a74c65e202873e9c7c59cae82bf0561f3877171dfafb46df87d55`. The regression checkpoint keeps the internal T8 format and serves as T9’s error head alongside the frozen T5 model and gallery. CPU replay selected exactly the same 640 and 3,200 IDs as the original 5070 computation. [Aggregate results](summary.json) · [Training and inference](../../../models/t9_reliability/README.md)
