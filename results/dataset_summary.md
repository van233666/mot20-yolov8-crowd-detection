# Dataset Summary

Generated with:

```bash
python scripts/summarize_mot.py --source ../yolo
python scripts/convert_mot_to_yolo.py --source ../yolo --output datasets/mot20_yolo
```

## Raw MOT Sequence

| Sequence | Images | Declared Frames | Resolution | Valid Pedestrian Boxes | Total Annotations |
| --- | ---: | ---: | ---: | ---: | ---: |
| MOT20-01 | 429 | 429 | 1920x1080 | 19,870 | 26,647 |

## Converted YOLO Dataset

| Split | Images |
| --- | ---: |
| Train | 322 |
| Validation | 86 |
| Temporal gap skipped | 21 |

The converted dataset contains 18,753 YOLO labels after excluding the temporal gap frames.
