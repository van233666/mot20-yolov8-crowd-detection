# Experiment Metrics

Fill this table only with metrics generated from reproducible runs. Do not use estimated or placeholder values in the final GitHub version.

| Experiment | Model | Image Size | Sliced Inference | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Notes |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Baseline | YOLOv8n | 640 | No | 0.891 | 0.554 | 0.930 | 0.785 | 30 epochs on MOT20-01, time-blocked validation |
| Model scale | YOLOv8s | 640 | No | 0.886 | 0.575 | 0.953 | 0.808 | Larger model improved recall and stricter localization, with similar mAP@0.5 |
| Higher resolution | YOLOv8n | 1280 | No | 0.919 | 0.596 | 0.956 | 0.831 | Higher input resolution improved recall and both mAP metrics |
| Higher resolution + scale | YOLOv8s | 1280 | No | 0.924 | 0.613 | 0.960 | 0.854 | Best verified run in the 2x2 ablation |
| Sliced inference | YOLOv8s | 1280 | Yes | TBD | TBD | TBD | TBD | Inference-only small-object strategy |

## Reproducibility Notes

- Dataset split: time-blocked split by sequence, with a temporal gap before validation frames.
- Random seed: 42 unless otherwise stated.
- Dataset files and model weights are not committed to GitHub.
- Each final number should link to a training log, validation command, or exported JSON file.

## Verified Runs

YOLOv8n baseline validation command:

```bash
python scripts/evaluate_yolov8.py --weights runs/detect/yolov8n_640_baseline_e30/weights/best.pt --data datasets/mot20_yolo/mot20.yaml --imgsz 640 --output results/yolov8n_640_baseline_e30_metrics.json
```

The first local training run was executed before the output-path cleanup, so its historical local weight path was:

```text
runs/detect/runs/detect/yolov8n_640_baseline_e30/weights/best.pt
```

The exported metrics are stored in `results/yolov8n_640_baseline_e30_metrics.json`.

YOLOv8s model-scale validation command:

```bash
python scripts/evaluate_yolov8.py --weights runs/detect/yolov8s_640_scale_e30/weights/best.pt --data datasets/mot20_yolo/mot20.yaml --imgsz 640 --output results/yolov8s_640_scale_e30_metrics.json
```

The exported metrics are stored in `results/yolov8s_640_scale_e30_metrics.json`.

YOLOv8n higher-resolution validation command:

```bash
python scripts/evaluate_yolov8.py --weights runs/detect/yolov8n_1280_resolution_e30/weights/best.pt --data datasets/mot20_yolo/mot20.yaml --imgsz 1280 --output results/yolov8n_1280_resolution_e30_metrics.json
```

The exported metrics are stored in `results/yolov8n_1280_resolution_e30_metrics.json`.

YOLOv8s higher-resolution validation command:

```bash
python scripts/evaluate_yolov8.py --weights runs/detect/yolov8s_1280_resolution_e30/weights/best.pt --data datasets/mot20_yolo/mot20.yaml --imgsz 1280 --output results/yolov8s_1280_resolution_e30_metrics.json
```

The exported metrics are stored in `results/yolov8s_1280_resolution_e30_metrics.json`.

## Ablation Note

At the same 640 px input size, `YOLOv8s` increased recall from `0.785` to `0.808` and mAP@0.5:0.95 from `0.554` to `0.575`, while mAP@0.5 stayed comparable (`0.891` vs. `0.886`). This suggests the larger model helped stricter localization and missed detections more than the loose IoU=0.5 metric.

Increasing `YOLOv8n` input size from 640 px to 1280 px produced a stronger gain: recall improved from `0.785` to `0.831`, mAP@0.5 from `0.891` to `0.919`, and mAP@0.5:0.95 from `0.554` to `0.596`. This supports the project hypothesis that higher spatial resolution helps dense-scene pedestrian detection.

The best run is `YOLOv8s` at 1280 px, with recall `0.854`, mAP@0.5 `0.924`, and mAP@0.5:0.95 `0.613`. Compared with the `YOLOv8n` 640 px baseline, this improves recall by `0.069` and mAP@0.5:0.95 by `0.059`.
