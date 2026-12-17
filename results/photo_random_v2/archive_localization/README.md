# Catalogue-based interpolation with TAR fallback

For each query, catalogue-based interpolation (CBI, V31) looks for a lower and a higher catalogue number in the same series among the 198,338 training references. We used 28,346 validation photos to fit 36 rules by collection and view type. Each rule required at least 30 accepted validation examples and a one-sided 90% Wilson lower bound of at least 0.90 for the fraction within 5 km.

| Method on the full test set | Interpolated | TAR predictions | Mean (km) | Median (km) | Below 25 km |
| --- | ---: | ---: | ---: | ---: | ---: |
| [TAR alone](../t5_reranker/report_metrics.json) | 0 | 56,674 | 14.47 | 1.10 | 48,006 |
| Interpolate whenever both neighbours exist | 47,804 | 8,870 | 11.10 | 1.44 | 49,617 |
| CBI + TAR using the validation rules | 25,704 | 30,970 | 10.94 | 0.85 | 50,339 |

The rules accepted 45.35% of test photos. On these 25,704 photos, interpolation reduced the mean error from 9.45 km with TAR to 1.66 km. It placed 24,541 (95.48%) within 5 km. Across all 56,674 queries, CBI + TAR placed 2,333 more photos below 25 km than TAR alone and 722 more than interpolating whenever possible.

[Detailed results](interpolate_report.json) include both policies under `results.test_in`. Use `archive_with_fallback_full` for the whole test set and `among_covered` for interpolated queries only.
