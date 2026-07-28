# Ablation Summary

## Model Scale at 640 px

| Model | Parameters | Image Size | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 3.0M | 640 | 0.930 | 0.785 | 0.891 | 0.554 |
| YOLOv8s | 11.1M | 640 | 0.953 | 0.808 | 0.886 | 0.575 |

## Input Resolution with YOLOv8n

| Model | Image Size | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 640 | 0.930 | 0.785 | 0.891 | 0.554 |
| YOLOv8n | 1280 | 0.956 | 0.831 | 0.919 | 0.596 |

## Full 2x2 Ablation

| Model | Image Size | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 640 | 0.930 | 0.785 | 0.891 | 0.554 |
| YOLOv8s | 640 | 0.953 | 0.808 | 0.886 | 0.575 |
| YOLOv8n | 1280 | 0.956 | 0.831 | 0.919 | 0.596 |
| YOLOv8s | 1280 | 0.960 | 0.854 | 0.924 | 0.613 |

## Interpretation

The larger `YOLOv8s` model improved recall and mAP@0.5:0.95 on the time-blocked MOT20-01 validation split, while mAP@0.5 stayed roughly unchanged. This suggests that increasing model capacity helped with stricter localization and missed detections, but did not produce a clear gain under the looser IoU=0.5 metric.

Increasing input resolution from 640 px to 1280 px produced a clearer gain than increasing model size at 640 px. The `YOLOv8n` 1280 px run improved recall, mAP@0.5, and mAP@0.5:0.95, which supports the project's focus on small and distant pedestrians in dense scenes.

The combined `YOLOv8s` 1280 px setting is the best verified run, achieving recall `0.854`, mAP@0.5 `0.924`, and mAP@0.5:0.95 `0.613`. Compared with the `YOLOv8n` 640 px baseline, it improves recall by `0.069` and mAP@0.5:0.95 by `0.059`.

This result is reported as a controlled ablation, not as a full MOT20 benchmark score. The current dataset uses one local MOT20 sequence and should be expanded before making broader claims.
