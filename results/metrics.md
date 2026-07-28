# Experiment Metrics

Fill this table only with metrics generated from reproducible runs. Do not use estimated or placeholder values in the final GitHub version.

| Experiment | Model | Image Size | Sliced Inference | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Notes |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Baseline | YOLOv8n | 640 | No | 0.891 | 0.554 | 0.930 | 0.785 | 30 epochs on MOT20-01, time-blocked validation |
| Model scale | YOLOv8s | 640 | No | TBD | TBD | TBD | TBD | Tests whether larger model helps dense scenes |
| Higher resolution | YOLOv8n | 1280 | No | TBD | TBD | TBD | TBD | Tests small/far-field pedestrian sensitivity |
| Higher resolution + scale | YOLOv8s | 1280 | No | TBD | TBD | TBD | TBD | Main training candidate |
| Sliced inference | YOLOv8s | 1280 | Yes | TBD | TBD | TBD | TBD | Inference-only small-object strategy |

## Reproducibility Notes

- Dataset split: time-blocked split by sequence, with a temporal gap before validation frames.
- Random seed: 42 unless otherwise stated.
- Dataset files and model weights are not committed to GitHub.
- Each final number should link to a training log, validation command, or exported JSON file.

## Verified Baseline

Validation command:

```bash
python scripts/evaluate_yolov8.py --weights runs/detect/yolov8n_640_baseline_e30/weights/best.pt --data datasets/mot20_yolo/mot20.yaml --imgsz 640 --output results/yolov8n_640_baseline_e30_metrics.json
```

Because the first local training run was executed before the output-path cleanup, the local weight path was:

```text
runs/detect/runs/detect/yolov8n_640_baseline_e30/weights/best.pt
```

The exported metrics are stored in `results/yolov8n_640_baseline_e30_metrics.json`.
