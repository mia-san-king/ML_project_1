# Time-Aware Retrieval (TAR)

TAR locates each query by retrieving 50 visually similar training photos, then scoring their dates and locations. It returns the camera position of the highest-scoring reference.

- The [CLIP training history](clip_history.json) shows validation medians of 10.70 km after epoch 1, 6.71 km after epoch 4 and 6.73 km after epoch 5. We kept epoch 4 to produce [768-dimensional features for the 283,358 real photos](refit_receipt.json). The CLIP validation error measures the training task of predicting a region.
- The [reranking curves](validation_selection.json) use all 28,346 validation photos. They give a date penalty weight of 1 and a location weight of 0.25. The gallery has 198,338 training photos and no synthetic variants.
- The [final TAR results](report_metrics.json) cover all 56,674 test photos. The mean error was 14.47 km and the median was 1.10 km. Of these photos, 48,006 (84.71%) had an error below 25 km.

The [training summary](summary.json) gives the evaluated ID hashes and the original artifact hashes. The feature receipt and training summary refer to the initial split assignment before availability filtering. The [released list](../../../datasets/photo_random_v2/) contains the usable photos. The test predictions and raw images stay private.
