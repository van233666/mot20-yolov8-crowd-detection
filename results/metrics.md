# Experiment Metrics

Fill this table only with metrics generated from reproducible runs. Do not use estimated or placeholder values in the final GitHub version.

| Experiment | Model | Image Size | Sliced Inference | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Notes |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Baseline | YOLOv8n | 640 | No | TBD | TBD | TBD | TBD | First reproducible baseline |
| Model scale | YOLOv8s | 640 | No | TBD | TBD | TBD | TBD | Tests whether larger model helps dense scenes |
| Higher resolution | YOLOv8n | 1280 | No | TBD | TBD | TBD | TBD | Tests small/far-field pedestrian sensitivity |
| Higher resolution + scale | YOLOv8s | 1280 | No | TBD | TBD | TBD | TBD | Main training candidate |
| Sliced inference | YOLOv8s | 1280 | Yes | TBD | TBD | TBD | TBD | Inference-only small-object strategy |

## Reproducibility Notes

- Dataset split: time-blocked split by sequence, with a temporal gap before validation frames.
- Random seed: 42 unless otherwise stated.
- Dataset files and model weights are not committed to GitHub.
- Each final number should link to a training log, validation command, or exported JSON file.
