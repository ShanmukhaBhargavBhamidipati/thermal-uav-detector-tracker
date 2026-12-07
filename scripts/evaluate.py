import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset, img2label_paths

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_WEIGHTS = ROOT / "weights" / "thermal_uav_26n.pt"
DEFAULT_DATA = ROOT / "DatasetSplit" / "data.yaml"
DEFAULT_OUTPUT = ROOT / "outputs" / "evaluation"

CONFIDENCE = 0.300
MATCH_IOU = 0.50
NMS_IOU = 0.70
IMAGE_SIZE = 960


def load_test_images(data):

    dataset = check_det_dataset(str(data))

    test_sources = dataset["test"]

    if isinstance(test_sources, (str, Path)):
        test_sources = [test_sources]

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

    image_paths = []

    for source in test_sources:
        source = Path(source)

        if source.is_dir():
            image_paths.extend(
                p.resolve()
                for p in source.rglob("*")
                if p.is_file() and p.suffix.lower() in extensions
            )

        elif source.suffix.lower() == ".txt":
            for line in source.read_text().splitlines():
                if not line.strip():
                    continue

                path = Path(line.strip())

                if not path.is_absolute():
                    path = source.parent / path

                image_paths.append(path.resolve())

        else:
            raise ValueError(f"Unsupported source: {source}")

    image_paths = sorted(set(image_paths))

    if not image_paths:
        raise RuntimeError("No test images found.")

    return image_paths


def load_ground_truth(label_path, width, height):

    boxes = []
    classes = []

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue

        cls, cx, cy, bw, bh = map(float, line.split())

        boxes.append(
            [
                np.clip((cx - bw / 2) * width, 0, width),
                np.clip((cy - bh / 2) * height, 0, height),
                np.clip((cx + bw / 2) * width, 0, width),
                np.clip((cy + bh / 2) * height, 0, height),
            ]
        )

        classes.append(int(cls))

    return (
        np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        np.asarray(classes, dtype=np.int64),
    )


def calculate_iou(box, gt_boxes):

    x1 = np.maximum(box[0], gt_boxes[:, 0])
    y1 = np.maximum(box[1], gt_boxes[:, 1])

    x2 = np.minimum(box[2], gt_boxes[:, 2])
    y2 = np.minimum(box[3], gt_boxes[:, 3])

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    box_area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])

    gt_areas = np.maximum(0, gt_boxes[:, 2] - gt_boxes[:, 0]) * np.maximum(
        0, gt_boxes[:, 3] - gt_boxes[:, 1]
    )

    union = box_area + gt_areas - intersection

    return intersection / np.maximum(union, 1e-9)


def match_predictions(
    pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes, match_iou
):

    order = np.argsort(-pred_scores, kind="stable")

    matched = np.zeros(len(gt_boxes), dtype=bool)

    tp = 0
    fp = 0

    for idx in order:
        candidates = np.where((~matched) & (gt_classes == pred_classes[idx]))[0]

        if len(candidates) == 0:
            fp += 1
            continue

        ious = calculate_iou(pred_boxes[idx], gt_boxes[candidates])

        best = np.argmax(ious)

        if ious[best] >= match_iou:
            tp += 1
            matched[candidates[best]] = True

        else:
            fp += 1

    fn = len(gt_boxes) - tp

    return tp, fp, fn


def main():

    parser = argparse.ArgumentParser(description="Evaluate the thermal UAV detector")

    parser.add_argument("--data", default=str(DEFAULT_DATA))

    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))

    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))

    parser.add_argument("--conf", type=float, default=CONFIDENCE)

    parser.add_argument("--match-iou", type=float, default=MATCH_IOU)

    parser.add_argument("--device", default=None)

    args = parser.parse_args()

    data = Path(args.data).resolve()
    weights = Path(args.weights).resolve()
    output = Path(args.output).resolve()

    if not data.is_file():
        parser.error(f"Dataset not found: {data}")

    if not weights.is_file():
        parser.error(f"Weights not found: {weights}")

    if not 0 <= args.conf <= 1:
        parser.error("Confidence must be between 0 and 1.")

    if not 0 <= args.match_iou <= 1:
        parser.error("Matching IoU must be between 0 and 1.")

    device = args.device

    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"

    output.mkdir(parents=True, exist_ok=True)

    image_paths = load_test_images(data)

    print(f"Model: {weights.name}")
    print(f"Test images: {len(image_paths)}")
    print(f"Confidence: {args.conf}")
    print(f"Matching IoU: {args.match_iou}")
    print(f"Device: {device}")

    model = YOLO(str(weights))

    total_tp = 0
    total_fp = 0
    total_fn = 0

    image_results = []

    for index, image_path in enumerate(image_paths, start=1):
        result = model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=args.conf,
            iou=NMS_IOU,
            max_det=300,
            device=device,
            augment=False,
            verbose=False,
            save=False,
            rect=True,
        )[0]

        height, width = result.orig_shape

        label_path = Path(img2label_paths([str(image_path)])[0])

        gt_boxes, gt_classes = load_ground_truth(label_path, width, height)

        pred_boxes = result.boxes.xyxy.cpu().numpy()

        pred_scores = result.boxes.conf.cpu().numpy()

        pred_classes = result.boxes.cls.cpu().numpy().astype(int)

        tp, fp, fn = match_predictions(
            pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes, args.match_iou
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        image_results.append(
            {
                "image": str(image_path),
                "ground_truth": len(gt_boxes),
                "predictions": len(pred_boxes),
                "TP": tp,
                "FP": fp,
                "FN": fn,
            }
        )

        if index % 50 == 0 or index == len(image_paths):
            print(f"Processed {index}/{len(image_paths)} images")

    precision = total_tp / max(total_tp + total_fp, 1)

    recall = total_tp / max(total_tp + total_fn, 1)

    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    summary = {
        "Confidence": args.conf,
        "Matching_IoU": args.match_iou,
        "Images": len(image_paths),
        "Ground_Truth": total_tp + total_fn,
        "Predictions": total_tp + total_fp,
        "TP": total_tp,
        "FP": total_fp,
        "TN": "N/A",
        "FN": total_fn,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
    }

    print("\n" + "=" * 60)
    print(f"TEST RESULTS AT CONFIDENCE {args.conf:.3f}")
    print("=" * 60)

    print(f"Test images     : {len(image_paths)}")
    print(f"Ground truth    : {total_tp + total_fn}")
    print(f"True positives  : {total_tp}")
    print(f"False positives : {total_fp}")
    print(f"False negatives : {total_fn}")
    print(f"Precision       : {precision:.4%}")
    print(f"Recall          : {recall:.4%}")
    print(f"F1-score        : {f1:.4%}")

    prefix = f"{weights.stem}_conf_{args.conf:g}_iou_{args.match_iou:g}"

    summary_path = output / f"{prefix}_summary.csv"

    per_image_path = output / f"{prefix}_per_image.csv"

    with open(summary_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary.keys())

        writer.writeheader()
        writer.writerow(summary)

    with open(per_image_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=image_results[0].keys())

        writer.writeheader()
        writer.writerows(image_results)

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()