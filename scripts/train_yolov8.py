from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: Path) -> Path:
    """Resolve a relative path against the repository when possible."""
    if path.is_absolute():
        return path
    repo_path = REPO_ROOT / path
    return repo_path if repo_path.exists() else path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLOv8 detector on the converted MOT20 dataset.")
    parser.add_argument("--data", type=Path, default=Path("datasets/mot20_yolo/mot20.yaml"))
    parser.add_argument("--model", default="yolov8n.pt", help="YOLOv8 checkpoint, such as yolov8n.pt or yolov8s.pt.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--device", default=None, help="CUDA device ID, cpu, or None for auto.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache", action="store_true", help="Cache images in RAM when supported.")
    parser.add_argument("--project", type=Path, default=Path("runs/detect"))
    parser.add_argument("--name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = resolve_path(Path(args.model))
    data_path = resolve_path(args.data)
    project_path = resolve_path(args.project)
    model = YOLO(str(model_path))
    run_name = args.name or f"{model_path.stem}_{args.imgsz}"

    train_kwargs = {
        "data": str(data_path),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "patience": args.patience,
        "close_mosaic": args.close_mosaic,
        "device": args.device,
        "seed": args.seed,
        "workers": args.workers,
        "name": run_name,
        "project": str(project_path),
        "exist_ok": True,
    }
    if args.cache:
        train_kwargs["cache"] = True

    model.train(**train_kwargs)


if __name__ == "__main__":
    main()
