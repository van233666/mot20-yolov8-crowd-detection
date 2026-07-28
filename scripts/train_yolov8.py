from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLOv8 detector on the converted MOT20 dataset.")
    parser.add_argument("--data", type=Path, default=Path("datasets/mot20_yolo/mot20.yaml"))
    parser.add_argument("--model", default="yolov8n.pt", help="YOLOv8 checkpoint, such as yolov8n.pt or yolov8s.pt.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="CUDA device ID, cpu, or None for auto.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", default=None, help="Optional Ultralytics output project directory.")
    parser.add_argument("--name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    run_name = args.name or f"{Path(args.model).stem}_{args.imgsz}"

    train_kwargs = {
        "data": str(args.data),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "device": args.device,
        "seed": args.seed,
        "workers": args.workers,
        "name": run_name,
        "exist_ok": True,
    }
    if args.project:
        train_kwargs["project"] = args.project

    model.train(**train_kwargs)


if __name__ == "__main__":
    main()
