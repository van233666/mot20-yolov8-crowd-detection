# Failure-Case Analysis

This analysis uses the best verified run, `YOLOv8s` at 1280 px, and compares predictions against the time-blocked MOT20-01 validation split.

Matching rule: prediction and ground-truth boxes are matched greedily at IoU >= 0.5. Red boxes are missed ground-truth pedestrians, blue boxes are false positives, and thin green boxes are matched ground-truth boxes.

| Case | Failure Type | Image | GT | TP | FP | FN | Precision | Recall |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | missed-detections | `MOT20-01_000410.jpg` | 50 | 40 | 5 | 10 | 0.889 | 0.800 |
| 2 | false-positives | `MOT20-01_000412.jpg` | 50 | 42 | 9 | 8 | 0.824 | 0.840 |
| 3 | hard-frame | `MOT20-01_000414.jpg` | 50 | 41 | 7 | 9 | 0.854 | 0.820 |

## Case 1: Missed Detections

Source frame: `MOT20-01_000410.jpg`

![missed-detections full frame](case_1_missed-detections_MOT20-01_000410.jpg)

Focused crop:

![missed-detections focused crop](case_1_missed-detections_MOT20-01_000410_crop.jpg)

## Case 2: False Positives

Source frame: `MOT20-01_000412.jpg`

![false-positives full frame](case_2_false-positives_MOT20-01_000412.jpg)

Focused crop:

![false-positives focused crop](case_2_false-positives_MOT20-01_000412_crop.jpg)

## Case 3: Hard Frame

Source frame: `MOT20-01_000414.jpg`

![hard-frame full frame](case_3_hard-frame_MOT20-01_000414.jpg)

Focused crop:

![hard-frame focused crop](case_3_hard-frame_MOT20-01_000414_crop.jpg)

## Interpretation

- Missed detections are concentrated in dense regions where pedestrians overlap heavily or occupy only a small number of pixels.
- False positives usually appear near human-like vertical structures or fragmented crowd regions.
- The 1280 px runs improve recall, but the remaining errors show why dense-scene pedestrian detection cannot be judged only by aggregate mAP.

This is an error-analysis artifact, not an official MOT20 benchmark report.
