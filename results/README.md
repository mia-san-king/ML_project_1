# Evaluation results

The [report results](photo_random_v2/) use the 16 December refit. The mean, median and percentage below 25 km refer to all **56,674** test photos, including fallback predictions. Distances are Euclidean in Swiss LV95. The separate [top 1% and 5% evaluation](photo_random_v2/geo_prior_fusion/) ranks photos by geometric match score before consulting their true locations.

| Dataset | TAR | GPF + LGV | CBI + TAR |
| --- | --- | --- | --- |
| [Random v2, report](../datasets/photo_random_v2/) | [TAR](photo_random_v2/t5_reranker/) | [GPF + LGV](photo_random_v2/geo_prior_fusion/) | [CBI + TAR](photo_random_v2/archive_localization/) |
| [Random v1, 54,100 test photos](../datasets/photo_random_v1/) | [TAR](photo_random_v1/t5_reranker/) | [Geographic](photo_random_v1/geo_prior_fusion/) | [Archive](photo_random_v1/archive_localization/) |
| [Blockwise, original benchmark](../datasets/geographic_v1/) | [TAR](geographic_v1/t5_reranker/) | [Geographic](geographic_v1/geo_prior_fusion/) | [Archive](geographic_v1/archive_localization/) |

The [random split comparison](photo_random_v2/comparison.json) separates the 54,100 shared test IDs from the 2,574 added test photos. The [paired gallery comparison](photo_random_v2/paired_gallery.json) covers 12,807 test photos common to the blockwise and random splits. The original blockwise experiments keep their own distance definitions, regional denominators and [source records](geographic_v1/sources.json).
