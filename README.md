# MOT20 YOLOv8 Crowd Detection

YOLOv8-based dense pedestrian detection experiments on MOT20, with controlled ablations and failure-case analysis for crowded, occluded scenes.

Repository: https://github.com/van233666/mot20-yolov8-crowd-detection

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
│   │   └── analysis.md
│   └── metrics.md
├── scripts/
│   ├── analyze_failure_cases.py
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

## Validate the Converted Dataset

Run this before training to check image/label pairing, normalized coordinates, class IDs, and train/validation frame overlap:

```bash
python scripts/validate_dataset.py --dataset datasets/mot20_yolo --output results/dataset_validation.json
```

## Train

Baseline:

```bash
python scripts/train_yolov8.py --data datasets/mot20_yolo/mot20.yaml --model yolov8n.pt --imgsz 640 --epochs 30 --batch 8 --name yolov8n_640_baseline_e30
```

Higher-resolution experiment:

```bash
python scripts/train_yolov8.py --data datasets/mot20_yolo/mot20.yaml --model yolov8s.pt --imgsz 1280 --epochs 30 --batch 4 --name yolov8s_1280_resolution_e30
```

## Evaluate

```bash
python scripts/evaluate_yolov8.py --weights runs/detect/yolov8s_1280_resolution_e30/weights/best.pt --data datasets/mot20_yolo/mot20.yaml --imgsz 1280 --output results/yolov8s_1280_resolution_e30_metrics.json
```

Copy verified results into `results/metrics.md`.

## Verified Results

The verified runs compare model scale and input resolution using `30 epochs` on the converted `MOT20-01` split.

| Model | Image Size | Epochs | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 640 | 30 | 0.930 | 0.785 | 0.891 | 0.554 |
| YOLOv8s | 640 | 30 | 0.953 | 0.808 | 0.886 | 0.575 |
| YOLOv8n | 1280 | 30 | 0.956 | 0.831 | 0.919 | 0.596 |
| YOLOv8s | 1280 | 30 | 0.960 | 0.854 | 0.924 | 0.613 |

Validation set: 86 images and 4,193 pedestrian instances. Full metrics are stored as JSON files in `results/`.

At the same input size, the larger `YOLOv8s` model improved recall and mAP@0.5:0.95, while mAP@0.5 remained comparable. This makes the result more useful as an ablation than as a single-score leaderboard claim.

Increasing input size from 640 px to 1280 px produced a clear gain for both model sizes. The best verified run is `YOLOv8s` at 1280 px, improving recall from the `YOLOv8n` 640 px baseline by `0.069` and mAP@0.5:0.95 by `0.059`.

These are controlled results on one local `MOT20-01` sequence. They are not an official full-MOT20 benchmark score and should not be presented as such.

YOLOv8n training curves:

![YOLOv8n 640 baseline training curves](results/figures/yolov8n_640_baseline_e30_results.png)

YOLOv8n 1280 training curves:

![YOLOv8n 1280 resolution training curves](results/figures/yolov8n_1280_resolution_e30_results.png)

YOLOv8s training curves:

![YOLOv8s 640 scale training curves](results/figures/yolov8s_640_scale_e30_results.png)

YOLOv8s 1280 training curves:

![YOLOv8s 1280 resolution training curves](results/figures/yolov8s_1280_resolution_e30_results.png)

YOLOv8n validation predictions:

![YOLOv8n 640 validation predictions](results/figures/yolov8n_640_baseline_e30_val_predictions.jpg)

YOLOv8n 1280 validation predictions:

![YOLOv8n 1280 validation predictions](results/figures/yolov8n_1280_resolution_e30_val_predictions.jpg)

YOLOv8s validation predictions:

![YOLOv8s 640 validation predictions](results/figures/yolov8s_640_scale_e30_val_predictions.jpg)

YOLOv8s 1280 validation predictions:

![YOLOv8s 1280 validation predictions](results/figures/yolov8s_1280_resolution_e30_val_predictions.jpg)

## Visualize Predictions

```bash
python scripts/predict_and_visualize.py --weights runs/detect/yolov8s_1280_resolution_e30/weights/best.pt --source datasets/mot20_yolo/images/val --imgsz 1280 --name predictions_1280
```

## Failure-Case Analysis

The best verified run, `YOLOv8s` at 1280 px, was further analyzed with IoU >= 0.5 matching to identify representative dense-scene errors. See [`results/failure_cases/analysis.md`](results/failure_cases/analysis.md) for annotated frames and focused crops.

| Case | Frame | FP | FN | Main Issue |
| --- | --- | ---: | ---: | --- |
| Missed detections | `MOT20-01_000410.jpg` | 5 | 10 | Overlapping pedestrians in dense regions |
| False positives | `MOT20-01_000412.jpg` | 9 | 8 | Human-like fragments and crowd clutter |
| Hard frame | `MOT20-01_000414.jpg` | 7 | 9 | Mixed occlusion and small pedestrian targets |

## Planned Experiments

| Experiment | Model | Image Size | Purpose |
| --- | --- | ---: | --- |
| Baseline | YOLOv8n | 640 | Completed: mAP@0.5 0.891, recall 0.785 |
| Model scale | YOLOv8s | 640 | Completed: recall 0.808, mAP@0.5:0.95 0.575 |
| Higher resolution | YOLOv8n | 1280 | Completed: mAP@0.5 0.919, recall 0.831 |
| Higher resolution + scale | YOLOv8s | 1280 | Completed: best run, recall 0.854, mAP@0.5:0.95 0.613 |
| Sliced inference | YOLOv8s | 1280 | Test an inference-only strategy for small targets |

## What This Project Demonstrates

- Building a reproducible detection pipeline from raw MOT annotations
- Understanding train/validation leakage risk in video-frame datasets
- Running controlled model and resolution ablations
- Reporting detection metrics without fabricated values
- Analyzing failure cases under occlusion and far-field small targets

## Scope and Limitations

This project began as an undergraduate course assignment and was extended with reproducible conversion, training, evaluation, and failure-analysis utilities. The current reported experiment uses one `MOT20-01` sequence, a time-blocked validation split, and four 30-epoch YOLOv8 runs. The main limitations are limited cross-sequence generalization evidence, no repeated-seed confidence intervals, and no completed sliced-inference comparison. These limitations are part of the result interpretation.

## Notes

This project is a personal academic project. It does not redistribute MOT20 data, model weights, or private data from internships.
