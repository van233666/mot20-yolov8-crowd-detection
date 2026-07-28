# MOT20 YOLOv8 Crowd Detection

YOLOv8-based dense pedestrian detection experiments on MOT20, with controlled ablations and failure-case analysis for crowded, occluded scenes.

## Project Motivation

Dense crowd scenes are difficult for object detectors because pedestrians are often heavily occluded, small, or visually merged with nearby people. This project studies how model scale, input resolution, and inference strategy affect pedestrian recall and error patterns on MOT20.

This repository is designed as a reproducible undergraduate AI project. It emphasizes experiment discipline rather than only reporting a final score.

## Current Local Data

The local starter data used for this project contains:

| Sequence | Resolution | Frames | Valid Pedestrian Boxes |
| --- | ---: | ---: | ---: |
| MOT20-01 | 1920x1080 | 429 | 19,870 |

The local `gt.txt` file contains 26,647 total annotations, of which 19,870 are valid pedestrian boxes under the default filter `confidence > 0` and `class == 1`.

The MOT20 dataset itself is not included in this repository. Download it from the official MOTChallenge source and place it locally before running conversion scripts.

Expected local layout:

```text
../yolo/
└── MOT20-01/
    └── MOT20-01/
        ├── img1/
        ├── gt/gt.txt
        ├── det/det.txt
        └── seqinfo.ini
```

## Repository Structure

```text
.
├── configs/
│   └── experiments.yaml
├── docs/
│   ├── cv_bullets.md
│   ├── github_upload.md
│   └── methodology.md
├── results/
│   ├── failure_cases/
│   └── metrics.md
├── scripts/
│   ├── convert_mot_to_yolo.py
│   ├── evaluate_yolov8.py
│   ├── predict_and_visualize.py
│   ├── summarize_mot.py
│   └── train_yolov8.py
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dataset Summary

```bash
python scripts/summarize_mot.py --source ../yolo
```

## Convert MOT20 to YOLO Format

```bash
python scripts/convert_mot_to_yolo.py --source ../yolo --output datasets/mot20_yolo
```

The converter uses a time-blocked split by sequence with a small temporal gap between training and validation frames. This avoids a random adjacent-frame split, which can make validation results look stronger than they really are.

Current conversion summary:

| Split | Images |
| --- | ---: |
| Train | 322 |
| Validation | 86 |
| Temporal gap skipped | 21 |

See `results/dataset_summary.md` for the raw and converted dataset summary.

The generated dataset file is:

```text
datasets/mot20_yolo/mot20.yaml
```

## Train

Baseline:

```bash
python scripts/train_yolov8.py --data datasets/mot20_yolo/mot20.yaml --model yolov8n.pt --imgsz 640 --epochs 50 --batch 8 --name yolov8n_640_baseline
```

Higher-resolution experiment:

```bash
python scripts/train_yolov8.py --data datasets/mot20_yolo/mot20.yaml --model yolov8s.pt --imgsz 1280 --epochs 50 --batch 4 --name yolov8s_1280_resolution
```

## Evaluate

```bash
python scripts/evaluate_yolov8.py --weights runs/detect/yolov8s_1280_resolution/weights/best.pt --data datasets/mot20_yolo/mot20.yaml --imgsz 1280 --output results/yolov8s_1280_metrics.json
```

Copy verified results into `results/metrics.md`.

## Verified Results

The first two verified runs compare model scale at the same `640 px` input size and `30 epochs` on the converted `MOT20-01` split.

| Model | Image Size | Epochs | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 640 | 30 | 0.930 | 0.785 | 0.891 | 0.554 |
| YOLOv8s | 640 | 30 | 0.953 | 0.808 | 0.886 | 0.575 |

Validation set: 86 images and 4,193 pedestrian instances. Full metrics are in `results/yolov8n_640_baseline_e30_metrics.json` and `results/yolov8s_640_scale_e30_metrics.json`.

At the same input size, the larger `YOLOv8s` model improved recall and mAP@0.5:0.95, while mAP@0.5 remained comparable. This makes the result more useful as an ablation than as a single-score leaderboard claim.

YOLOv8n training curves:

![YOLOv8n 640 baseline training curves](results/figures/yolov8n_640_baseline_e30_results.png)

YOLOv8s training curves:

![YOLOv8s 640 scale training curves](results/figures/yolov8s_640_scale_e30_results.png)

YOLOv8n validation predictions:

![YOLOv8n 640 validation predictions](results/figures/yolov8n_640_baseline_e30_val_predictions.jpg)

YOLOv8s validation predictions:

![YOLOv8s 640 validation predictions](results/figures/yolov8s_640_scale_e30_val_predictions.jpg)

## Visualize Predictions

```bash
python scripts/predict_and_visualize.py --weights runs/detect/yolov8s_1280_resolution/weights/best.pt --source datasets/mot20_yolo/images/val --imgsz 1280 --name predictions_1280
```

Select representative outputs and document failure cases in `results/failure_cases/`.

## Planned Experiments

| Experiment | Model | Image Size | Purpose |
| --- | --- | ---: | --- |
| Baseline | YOLOv8n | 640 | Completed: mAP@0.5 0.891, recall 0.785 |
| Model scale | YOLOv8s | 640 | Completed: recall 0.808, mAP@0.5:0.95 0.575 |
| Higher resolution | YOLOv8n | 1280 | Test sensitivity to small and distant pedestrians |
| Higher resolution + scale | YOLOv8s | 1280 | Main candidate for improved recall |
| Sliced inference | YOLOv8s | 1280 | Test an inference-only strategy for small targets |

## What This Project Demonstrates

- Building a reproducible detection pipeline from raw MOT annotations
- Understanding train/validation leakage risk in video-frame datasets
- Running controlled model and resolution ablations
- Reporting detection metrics without fabricated values
- Analyzing failure cases under occlusion and far-field small targets

## Notes

This project is a personal academic project. It does not redistribute MOT20 data, model weights, or private data from internships.
