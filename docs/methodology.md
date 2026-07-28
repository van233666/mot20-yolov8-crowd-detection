# Methodology

## Goal

This project evaluates how YOLOv8 behaves on dense pedestrian detection under heavy occlusion and small-target conditions. The focus is not only final accuracy, but also controlled comparison and failure analysis.

## Data Conversion

MOTChallenge ground-truth boxes use:

```text
frame, id, left, top, width, height, confidence, class, visibility
```

The converter maps valid pedestrian boxes to YOLO detection labels:

```text
class_id x_center y_center width height
```

All coordinates are normalized by image width and height. Invalid or clipped boxes are ignored after boundary clipping.

## Split Strategy

Random frame-level splitting can leak nearly identical adjacent frames into both training and validation. This project uses a time-blocked split per sequence:

- Earlier frames are used for training.
- A small temporal gap is skipped.
- Later frames are used for validation.

This is still not equivalent to a full cross-sequence benchmark, but it is more defensible than a random adjacent-frame split for a beginner project.

## Experiment Design

The planned ablation isolates one factor at a time:

- Model scale: `YOLOv8n` vs. `YOLOv8s`
- Input resolution: `640` vs. `1280`
- Inference strategy: standard inference vs. sliced tile-based inference

The final README should report only metrics that can be reproduced from scripts, logs, and saved configs.

## Metrics

The main metrics are:

- `mAP@0.5`
- `mAP@0.5:0.95`
- `Precision`
- `Recall`

For admissions review, recall and failure cases are especially important because the project motivation is missed pedestrians in dense scenes.
