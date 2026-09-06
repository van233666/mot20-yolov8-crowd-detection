from __future__ import annotations

import argparse
import json
from pathlib import Path

import ultralytics
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLOv8 detector and export summary metrics.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to a YOLOv8 weights file, usually best.pt.")
    parser.add_argument("--data", type=Path, default=Path("datasets/mot20_yolo/mot20.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--output", type=Path, default=Path("results/latest_metrics.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(str(args.weights))
    metrics = model.val(
        data=str(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        split=args.split,
        conf=args.conf,
        iou=args.iou,
    )

    summary = {key: float(value) for key, value in metrics.results_dict.items()}
    summary["metadata"] = {
        "weights": str(args.weights.resolve()),
        "data": str(args.data.resolve()),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "device": args.device,
        "split": args.split,
        "conf": args.conf,
        "iou": args.iou,
        "ultralytics_version": ultralytics.__version__,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
