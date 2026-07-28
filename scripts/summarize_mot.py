from __future__ import annotations

import argparse
import configparser
from pathlib import Path


def summarize_sequence(sequence_dir: Path) -> dict[str, int | str]:
    parser = configparser.ConfigParser()
    parser.read(sequence_dir / "seqinfo.ini", encoding="utf-8")
    section = parser["Sequence"]
    gt_file = sequence_dir / "gt" / "gt.txt"
    image_dir = sequence_dir / section.get("imDir", "img1")

    frame_count = len(list(image_dir.glob(f"*{section.get('imExt', '.jpg')}")))
    annotation_count = 0
    valid_pedestrian_count = 0
    with gt_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            annotation_count += 1
            confidence = int(float(parts[6]))
            mot_class = int(float(parts[7]))
            if confidence > 0 and mot_class == 1:
                valid_pedestrian_count += 1

    return {
        "name": section.get("name", sequence_dir.name),
        "width": section.getint("imWidth"),
        "height": section.getint("imHeight"),
        "declared_frames": section.getint("seqLength"),
        "image_files": frame_count,
        "annotations": annotation_count,
        "valid_pedestrians": valid_pedestrian_count,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize local MOT sequence metadata and annotation counts.")
    parser.add_argument("--source", type=Path, default=Path("../yolo"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sequence_dirs = sorted(path.parent for path in args.source.resolve().rglob("seqinfo.ini"))
    if not sequence_dirs:
        raise FileNotFoundError(f"No seqinfo.ini files found under {args.source}")

    for sequence_dir in sequence_dirs:
        summary = summarize_sequence(sequence_dir)
        print(
            f"{summary['name']}: {summary['image_files']}/{summary['declared_frames']} images, "
            f"{summary['width']}x{summary['height']}, "
            f"{summary['valid_pedestrians']} valid pedestrian boxes "
            f"({summary['annotations']} total annotations)"
        )


if __name__ == "__main__":
    main()
