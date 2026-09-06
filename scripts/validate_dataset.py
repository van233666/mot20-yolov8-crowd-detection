from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate an image/YOLO-label dataset before training or evaluation."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/mot20_yolo"),
        help="Converted YOLO dataset containing images/ and labels/ directories.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    return parser.parse_args()


def parse_label_file(label_path: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    box_count = 0
    with label_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                errors.append(f"{label_path}:{line_number}: expected 5 fields")
                continue
            try:
                class_id = int(float(parts[0]))
                coordinates = [float(value) for value in parts[1:]]
            except ValueError:
                errors.append(f"{label_path}:{line_number}: non-numeric label")
                continue
            if class_id != 0:
                errors.append(f"{label_path}:{line_number}: unexpected class {class_id}")
            if any(value < 0.0 or value > 1.0 for value in coordinates):
                errors.append(f"{label_path}:{line_number}: coordinate outside [0, 1]")
            if coordinates[2] <= 0.0 or coordinates[3] <= 0.0:
                errors.append(f"{label_path}:{line_number}: non-positive box size")
            box_count += 1
    return box_count, errors


def split_report(dataset_root: Path, split: str) -> dict[str, object]:
    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split
    image_paths = (
        sorted(path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if image_dir.exists()
        else []
    )
    label_paths = sorted(label_dir.glob("*.txt")) if label_dir.exists() else []
    image_stems = {path.stem for path in image_paths}
    label_stems = {path.stem for path in label_paths}
    missing_labels = sorted(image_stems - label_stems)
    orphan_labels = sorted(label_stems - image_stems)

    errors: list[str] = []
    total_boxes = 0
    for label_path in label_paths:
        count, label_errors = parse_label_file(label_path)
        total_boxes += count
        errors.extend(label_errors)

    return {
        "images": len(image_paths),
        "labels": len(label_paths),
        "boxes": total_boxes,
        "missing_labels": missing_labels,
        "orphan_labels": orphan_labels,
        "errors": errors,
    }


def frame_ids(dataset_root: Path, split: str) -> set[str]:
    image_dir = dataset_root / "images" / split
    if not image_dir.exists():
        return set()
    return {
        image_path.stem
        for image_path in image_dir.iterdir()
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES
    }


def validate_dataset(dataset_root: Path) -> dict[str, object]:
    reports = {split: split_report(dataset_root, split) for split in ("train", "val")}
    train_frames = frame_ids(dataset_root, "train")
    val_frames = frame_ids(dataset_root, "val")
    overlap = sorted(train_frames & val_frames)
    errors: list[str] = []
    for split, report in reports.items():
        errors.extend(report["errors"])  # type: ignore[arg-type]
        if report["missing_labels"] or report["orphan_labels"]:  # type: ignore[index]
            errors.append(f"{split}: image/label pairing mismatch")
    if overlap:
        errors.append(f"train/val frame-id overlap: {overlap[:10]}")

    return {
        "dataset": str(dataset_root.resolve()),
        "splits": reports,
        "train_val_frame_overlap": overlap,
        "valid": not errors,
        "errors": errors,
    }


def main() -> int:
    args = parse_args()
    dataset_root = args.dataset.resolve()
    if not dataset_root.exists():
        print(f"Dataset not found: {dataset_root}", file=sys.stderr)
        return 2

    report = validate_dataset(dataset_root)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    if report["valid"]:
        print("Dataset validation passed.")
        return 0
    print("Dataset validation failed.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
