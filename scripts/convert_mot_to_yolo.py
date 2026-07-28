from __future__ import annotations

import argparse
import configparser
import shutil
from dataclasses import dataclass
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, desc=None):
        if desc:
            print(desc)
        return iterable


@dataclass(frozen=True)
class SequenceInfo:
    name: str
    directory: Path
    image_directory: Path
    ground_truth_file: Path
    width: int
    height: int
    length: int
    extension: str


def read_sequence_info(sequence_directory: Path) -> SequenceInfo:
    config_path = sequence_directory / "seqinfo.ini"
    ground_truth_file = sequence_directory / "gt" / "gt.txt"
    if not config_path.exists() or not ground_truth_file.exists():
        raise FileNotFoundError(f"Missing seqinfo.ini or gt/gt.txt in {sequence_directory}")

    parser = configparser.ConfigParser()
    parser.read(config_path, encoding="utf-8")
    section = parser["Sequence"]
    image_directory = sequence_directory / section.get("imDir", "img1")

    return SequenceInfo(
        name=section.get("name", sequence_directory.name),
        directory=sequence_directory,
        image_directory=image_directory,
        ground_truth_file=ground_truth_file,
        width=section.getint("imWidth"),
        height=section.getint("imHeight"),
        length=section.getint("seqLength"),
        extension=section.get("imExt", ".jpg"),
    )


def find_sequences(source_root: Path) -> list[SequenceInfo]:
    sequence_dirs = sorted(path.parent for path in source_root.rglob("seqinfo.ini"))
    sequences = []
    for sequence_dir in sequence_dirs:
        try:
            sequences.append(read_sequence_info(sequence_dir))
        except FileNotFoundError:
            continue
    if not sequences:
        raise FileNotFoundError(f"No MOT sequences found under {source_root}")
    return sequences


def load_yolo_labels(sequence: SequenceInfo, include_mot_classes: set[int]) -> dict[int, list[str]]:
    labels_by_frame: dict[int, list[str]] = {}
    with sequence.ground_truth_file.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split(",")
            if len(parts) < 7:
                continue

            frame_id = int(float(parts[0]))
            left = float(parts[2])
            top = float(parts[3])
            bbox_width = float(parts[4])
            bbox_height = float(parts[5])
            confidence = int(float(parts[6]))
            mot_class = int(float(parts[7])) if len(parts) > 7 and parts[7] else 1

            if confidence <= 0 or mot_class not in include_mot_classes:
                continue

            x_min = max(0.0, left)
            y_min = max(0.0, top)
            x_max = min(float(sequence.width), left + bbox_width)
            y_max = min(float(sequence.height), top + bbox_height)
            if x_max <= x_min or y_max <= y_min:
                continue

            x_center = ((x_min + x_max) / 2.0) / sequence.width
            y_center = ((y_min + y_max) / 2.0) / sequence.height
            normalized_width = (x_max - x_min) / sequence.width
            normalized_height = (y_max - y_min) / sequence.height

            labels_by_frame.setdefault(frame_id, []).append(
                f"0 {x_center:.6f} {y_center:.6f} {normalized_width:.6f} {normalized_height:.6f}"
            )
    return labels_by_frame


def assign_split(frame_id: int, sequence_length: int, val_ratio: float, gap_ratio: float) -> str | None:
    val_count = max(1, round(sequence_length * val_ratio))
    gap_count = max(0, round(sequence_length * gap_ratio))
    val_start = sequence_length - val_count + 1
    gap_start = max(1, val_start - gap_count)

    if frame_id >= val_start:
        return "val"
    if frame_id < gap_start:
        return "train"
    return None


def write_dataset_yaml(output_root: Path) -> None:
    yaml_text = "\n".join(
        [
            f"path: {output_root.resolve().as_posix()}",
            "train: images/train",
            "val: images/val",
            "names:",
            "  0: pedestrian",
            "",
        ]
    )
    (output_root / "mot20.yaml").write_text(yaml_text, encoding="utf-8")


def convert_sequences(
    sequences: list[SequenceInfo],
    output_root: Path,
    val_ratio: float,
    gap_ratio: float,
    copy_images: bool,
    include_mot_classes: set[int],
) -> dict[str, int]:
    counters = {"train_images": 0, "val_images": 0, "skipped_gap_frames": 0, "labels": 0}
    for split_name in ["train", "val"]:
        (output_root / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    for sequence in sequences:
        labels_by_frame = load_yolo_labels(sequence, include_mot_classes)
        for frame_id in tqdm(range(1, sequence.length + 1), desc=f"Converting {sequence.name}"):
            split_name = assign_split(frame_id, sequence.length, val_ratio, gap_ratio)
            if split_name is None:
                counters["skipped_gap_frames"] += 1
                continue

            source_image = sequence.image_directory / f"{frame_id:06d}{sequence.extension}"
            if not source_image.exists():
                continue

            output_stem = f"{sequence.name}_{frame_id:06d}"
            output_image = output_root / "images" / split_name / f"{output_stem}{sequence.extension}"
            output_label = output_root / "labels" / split_name / f"{output_stem}.txt"

            frame_labels = labels_by_frame.get(frame_id, [])
            output_label.write_text("\n".join(frame_labels) + ("\n" if frame_labels else ""), encoding="utf-8")
            counters["labels"] += len(frame_labels)

            if copy_images:
                shutil.copy2(source_image, output_image)

            counters[f"{split_name}_images"] += 1

    write_dataset_yaml(output_root)
    return counters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert MOTChallenge annotations to YOLO detection format.")
    parser.add_argument("--source", type=Path, default=Path("../yolo"), help="Root directory containing MOT sequences.")
    parser.add_argument("--output", type=Path, default=Path("datasets/mot20_yolo"), help="Converted YOLO dataset path.")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Validation frame ratio per sequence.")
    parser.add_argument("--gap-ratio", type=float, default=0.05, help="Temporal gap ratio between train and validation frames.")
    parser.add_argument("--mot-classes", type=int, nargs="+", default=[1], help="MOT class IDs to keep as pedestrian.")
    parser.add_argument("--no-copy-images", action="store_true", help="Write labels and YAML without copying images.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_root = args.source.resolve()
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    sequences = find_sequences(source_root)
    counters = convert_sequences(
        sequences=sequences,
        output_root=output_root,
        val_ratio=args.val_ratio,
        gap_ratio=args.gap_ratio,
        copy_images=not args.no_copy_images,
        include_mot_classes=set(args.mot_classes),
    )

    print("Conversion complete.")
    print(f"Sequences: {', '.join(sequence.name for sequence in sequences)}")
    print(f"Train images: {counters['train_images']}")
    print(f"Validation images: {counters['val_images']}")
    print(f"Skipped gap frames: {counters['skipped_gap_frames']}")
    print(f"YOLO labels: {counters['labels']}")
    print(f"Dataset YAML: {output_root / 'mot20.yaml'}")


if __name__ == "__main__":
    main()
