# Resolution Summary

## YOLOv8n: 640 px vs. 1280 px

| Image Size | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| ---: | ---: | ---: | ---: | ---: |
| 640 | 0.930 | 0.785 | 0.891 | 0.554 |
| 1280 | 0.956 | 0.831 | 0.919 | 0.596 |

## YOLOv8s: 640 px vs. 1280 px

| Image Size | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| ---: | ---: | ---: | ---: | ---: |
| 640 | 0.953 | 0.808 | 0.886 | 0.575 |
| 1280 | 0.960 | 0.854 | 0.924 | 0.613 |

## Interpretation

The higher-resolution run produced the strongest improvement so far. Recall increased by `0.046`, mAP@0.5 increased by `0.028`, and mAP@0.5:0.95 increased by `0.042`.

This result is consistent with the project motivation: dense crowd scenes contain many small and partially occluded pedestrians, and higher input resolution can preserve more spatial detail for detection.

The same pattern also holds for `YOLOv8s`: moving from 640 px to 1280 px increased recall by `0.046`, mAP@0.5 by `0.038`, and mAP@0.5:0.95 by `0.038`.

The result should still be interpreted conservatively because the current validation split is based on one MOT20 sequence, not the full MOT20 benchmark.
