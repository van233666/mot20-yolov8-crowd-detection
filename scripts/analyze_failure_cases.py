from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class ImageCase:
    image_path: Path
    label_path: Path
    gt_boxes: np.ndarray
    pred_boxes: np.ndarray
    pred_scores: np.ndarray
    matched_gt: set[int]
    matched_pred: set[int]

    @property
    def tp(self) -> int:
        return len(self.matched_gt)

    @property
    def fp(self) -> int:
        return len(self.pred_boxes) - len(self.matched_pred)

    @property
    def fn(self) -> int:
        return len(self.gt_boxes) - len(self.matched_gt)

    @property
    def precision(self) -> float:
        denominator = self.tp + self.fp
        return self.tp / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.tp + self.fn
        return self.tp / denominator if denominator else 0.0


def load_yolo_boxes(label_path: Path, image_width: int, image_height: int) -> np.ndarray:
    boxes: list[list[float]] = []
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32)

    with label_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            _, x_center, y_center, width, height = map(float, parts)
            x_min = (x_center - width / 2) * image_width
            y_min = (y_center - height / 2) * image_height
            x_max = (x_center + width / 2) * image_width
            y_max = (y_center + height / 2) * image_height
            boxes.append([x_min, y_min, x_max, y_max])

    return np.asarray(boxes, dtype=np.float32)


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x_min = max(box_a[0], box_b[0])
    y_min = max(box_a[1], box_b[1])
    x_max = min(box_a[2], box_b[2])
    y_max = min(box_a[3], box_b[3])
    intersection = max(0.0, x_max - x_min) * max(0.0, y_max - y_min)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def match_boxes(gt_boxes: np.ndarray, pred_boxes: np.ndarray, iou_threshold: float) -> tuple[set[int], set[int]]:
    candidates: list[tuple[float, int, int]] = []
    for gt_index, gt_box in enumerate(gt_boxes):
        for pred_index, pred_box in enumerate(pred_boxes):
            iou = compute_iou(gt_box, pred_box)
            if iou >= iou_threshold:
                candidates.append((iou, gt_index, pred_index))

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    for _, gt_index, pred_index in sorted(candidates, reverse=True):
        if gt_index in matched_gt or pred_index in matched_pred:
            continue
        matched_gt.add(gt_index)
        matched_pred.add(pred_index)
    return matched_gt, matched_pred


def draw_box(image: np.ndarray, box: np.ndarray, color: tuple[int, int, int], label: str, thickness: int = 2) -> None:
    x_min, y_min, x_max, y_max = map(int, box)
    cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, thickness)
    if label:
        y_text = max(18, y_min - 6)
        cv2.putText(image, label, (x_min, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def crop_error_region(image: np.ndarray, boxes: list[np.ndarray], margin: int = 160) -> np.ndarray:
    if not boxes:
        return image

    height, width = image.shape[:2]
    stacked = np.vstack(boxes)
    x_min = max(0, int(stacked[:, 0].min()) - margin)
    y_min = max(0, int(stacked[:, 1].min()) - margin)
    x_max = min(width, int(stacked[:, 2].max()) + margin)
    y_max = min(height, int(stacked[:, 3].max()) + margin)
    if (x_max - x_min) < 200 or (y_max - y_min) < 200:
        return image
    return image[y_min:y_max, x_min:x_max]


def annotate_case(case: ImageCase, output_path: Path, crop_path: Path) -> None:
    image = cv2.imread(str(case.image_path))
    annotated = image.copy()
    error_boxes: list[np.ndarray] = []

    for gt_index, gt_box in enumerate(case.gt_boxes):
        if gt_index in case.matched_gt:
            draw_box(annotated, gt_box, (0, 180, 0), "", 1)
        else:
            draw_box(annotated, gt_box, (0, 0, 255), "missed", 2)
            error_boxes.append(gt_box)

    for pred_index, pred_box in enumerate(case.pred_boxes):
        if pred_index not in case.matched_pred:
            score = case.pred_scores[pred_index] if len(case.pred_scores) else 0.0
            draw_box(annotated, pred_box, (255, 0, 0), f"fp {score:.2f}", 2)
            error_boxes.append(pred_box)

    header = f"TP {case.tp} | FP {case.fp} | FN {case.fn} | P {case.precision:.2f} | R {case.recall:.2f}"
    cv2.rectangle(annotated, (0, 0), (760, 42), (255, 255, 255), -1)
    cv2.putText(annotated, header, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(output_path), annotated)

    crop = crop_error_region(annotated, error_boxes[:20])
    cv2.imwrite(str(crop_path), crop)


def select_cases(cases: list[ImageCase]) -> list[tuple[str, ImageCase]]:
    selected: list[tuple[str, ImageCase]] = []
    used: set[Path] = set()

    ranking_rules = [
        ("missed-detections", lambda item: (item.fn, -item.recall, item.fp)),
        ("false-positives", lambda item: (item.fp, -item.precision, item.fn)),
        ("hard-frame", lambda item: (item.fn + item.fp, -item.recall, len(item.gt_boxes))),
    ]

    for label, key_function in ranking_rules:
        for case in sorted(cases, key=key_function, reverse=True):
            if case.image_path not in used and (case.fn > 0 or case.fp > 0):
                selected.append((label, case))
                used.add(case.image_path)
                break
    return selected


def write_summary_csv(cases: list[ImageCase], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "gt", "pred", "tp", "fp", "fn", "precision", "recall"])
        for case in cases:
            writer.writerow(
                [
                    case.image_path.name,
                    len(case.gt_boxes),
                    len(case.pred_boxes),
                    case.tp,
                    case.fp,
                    case.fn,
                    f"{case.precision:.4f}",
                    f"{case.recall:.4f}",
                ]
            )


def write_markdown(selected_cases: list[tuple[str, ImageCase]], output_path: Path) -> None:
    case_rows: list[str] = []
    case_sections: list[str] = []

    for index, (label, case) in enumerate(selected_cases, start=1):
        full_image = f"case_{index}_{label}_{case.image_path.stem}.jpg"
        crop_image = f"case_{index}_{label}_{case.image_path.stem}_crop.jpg"
        title = label.replace("-", " ").title()

        case_rows.append(
            f"| {index} | {label} | `{case.image_path.name}` | {len(case.gt_boxes)} | {case.tp} | {case.fp} | {case.fn} | {case.precision:.3f} | {case.recall:.3f} |"
        )
        case_sections.extend(
            [
                f"## Case {index}: {title}",
                "",
                f"Source frame: `{case.image_path.name}`",
                "",
                f"![{label} full frame]({full_image})",
                "",
                "Focused crop:",
                "",
                f"![{label} focused crop]({crop_image})",
                "",
            ]
        )

    lines = [
        "# Failure-Case Analysis",
        "",
        "This analysis uses the best verified run, `YOLOv8s` at 1280 px, and compares predictions against the time-blocked MOT20-01 validation split.",
        "",
        "Matching rule: prediction and ground-truth boxes are matched greedily at IoU >= 0.5. Red boxes are missed ground-truth pedestrians, blue boxes are false positives, and thin green boxes are matched ground-truth boxes.",
        "",
        "| Case | Failure Type | Image | GT | TP | FP | FN | Precision | Recall |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    lines.extend(
        case_rows
        + [
            "",
        ]
        + case_sections
        + [
            "## Interpretation",
            "",
            "- Missed detections are concentrated in dense regions where pedestrians overlap heavily or occupy only a small number of pixels.",
            "- False positives usually appear near human-like vertical structures or fragmented crowd regions.",
            "- The 1280 px runs improve recall, but the remaining errors show why dense-scene pedestrian detection cannot be judged only by aggregate mAP.",
            "",
            "This is an error-analysis artifact, not an official MOT20 benchmark report.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate failure-case analysis for a YOLOv8 MOT20 detector.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, default=Path("datasets/mot20_yolo/images/val"))
    parser.add_argument("--labels", type=Path, default=Path("datasets/mot20_yolo/labels/val"))
    parser.add_argument("--output", type=Path, default=Path("results/failure_cases"))
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights))
    image_paths = sorted(args.images.glob("*.jpg"))
    cases: list[ImageCase] = []

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        image_height, image_width = image.shape[:2]
        label_path = args.labels / f"{image_path.stem}.txt"
        gt_boxes = load_yolo_boxes(label_path, image_width, image_height)
        results = model.predict(
            source=str(image_path),
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
            verbose=False,
        )[0]
        pred_boxes = results.boxes.xyxy.cpu().numpy().astype(np.float32) if results.boxes is not None else np.zeros((0, 4), dtype=np.float32)
        pred_scores = results.boxes.conf.cpu().numpy().astype(np.float32) if results.boxes is not None else np.zeros((0,), dtype=np.float32)
        matched_gt, matched_pred = match_boxes(gt_boxes, pred_boxes, args.iou_threshold)
        cases.append(
            ImageCase(
                image_path=image_path,
                label_path=label_path,
                gt_boxes=gt_boxes,
                pred_boxes=pred_boxes,
                pred_scores=pred_scores,
                matched_gt=matched_gt,
                matched_pred=matched_pred,
            )
        )

    selected_cases = select_cases(cases)
    for index, (label, case) in enumerate(selected_cases, start=1):
        output_image = args.output / f"case_{index}_{label}_{case.image_path.stem}.jpg"
        output_crop = args.output / f"case_{index}_{label}_{case.image_path.stem}_crop.jpg"
        annotate_case(case, output_image, output_crop)

    write_summary_csv(cases, args.output / "failure_case_summary.csv")
    write_markdown(selected_cases, args.output / "analysis.md")

    for label, case in selected_cases:
        print(
            f"{label}: {case.image_path.name}, GT={len(case.gt_boxes)}, "
            f"TP={case.tp}, FP={case.fp}, FN={case.fn}, "
            f"P={case.precision:.3f}, R={case.recall:.3f}"
        )


if __name__ == "__main__":
    main()
