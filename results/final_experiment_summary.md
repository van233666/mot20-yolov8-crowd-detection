# Final Experiment Summary

## Best Verified Run

| Model | Image Size | Epochs | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8s | 1280 | 30 | 0.960 | 0.854 | 0.924 | 0.613 |

## Baseline Comparison

| Setting | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n 640 | 0.930 | 0.785 | 0.891 | 0.554 |
| YOLOv8s 1280 | 0.960 | 0.854 | 0.924 | 0.613 |
| Absolute gain | +0.030 | +0.069 | +0.033 | +0.059 |

## Interpretation

The full 2x2 ablation shows that input resolution is the stronger factor, while combining higher resolution with a larger model gives the best verified result. This supports the project hypothesis that dense pedestrian scenes benefit from preserving more spatial detail, especially for small or partially occluded targets.

The result should be interpreted as a controlled undergraduate project on a local MOT20-01 split, not as an official MOT20 benchmark score.
