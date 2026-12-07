import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from evaluate import load_test_images
from ultralytics import YOLO
from ultralytics.data.utils import img2label_paths
from ultralytics.utils.metrics import box_iou

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA = ROOT / "DatasetSplit" / "data.yaml"

DEFAULT_CURRENT = ROOT / "weights" / "thermal_uav_26n.pt"

DEFAULT_PREVIOUS = ROOT / "weights" / "multi_drone_best.pt"

DEFAULT_REPORT = ROOT / "outputs" / "comparison" / "comparison_report.csv"

IMGSZ = 960
CONF = 0.3
IOU = 0.5
NMS_IOU = 0.7
WARMUP = 20


def sync(device):

    if str(device).lower() != "cpu":
        torch.cuda.synchronize(int(device))


def evaluate(weights, data, images, device):

    model = YOLO(str(weights))

    # Standard mAP evaluation

    metrics = model.val(
        data=str(data),
        split="test",
        imgsz=IMGSZ,
        batch=1,
        conf=0.001,
        iou=NMS_IOU,
        device=device,
        workers=0,
        plots=False,
        verbose=False,
        project=str(ROOT / "outputs" / "comparison"),
        name=f"val_{weights.stem}",
        exist_ok=False,
    )

    map50 = metrics.box.map50
    map5095 = metrics.box.map

    tp = fp = fn = 0

    inference_times = []
    latencies = []

    # Warmup

    warmup_image = cv2.imread(str(images[0]))

    if warmup_image is None:
        raise RuntimeError(f"Cannot read image: {images[0]}")

    print(f"Warming up for {WARMUP} iterations...")

    for _ in range(WARMUP):
        model.predict(
            warmup_image,
            imgsz=IMGSZ,
            conf=CONF,
            iou=NMS_IOU,
            device=device,
            verbose=False,
            save=False,
        )

    # Fixed-confidence evaluation

    for index, path in enumerate(images):
        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(f"Cannot read image: {path}")

        h, w = image.shape[:2]

        sync(device)

        start = time.perf_counter()

        result = model.predict(
            image,
            imgsz=IMGSZ,
            conf=CONF,
            iou=NMS_IOU,
            device=device,
            verbose=False,
            save=False,
        )[0]

        sync(device)

        latency = (time.perf_counter() - start) * 1000

        latencies.append(latency)

        inference_times.append(result.speed["inference"])

        # Predicted bounding boxes

        predictions = result.boxes.xyxy.cpu()

        scores = result.boxes.conf.cpu()

        # Load ground-truth bounding boxes

        label_path = Path(img2label_paths([str(path)])[0])

        if not label_path.is_file():
            raise FileNotFoundError(label_path)

        gt = []

        for line in label_path.read_text().splitlines():
            if not line.strip():
                continue

            _cls, cx, cy, bw, bh = map(float, line.split())

            gt.append(
                [
                    (cx - bw / 2) * w,
                    (cy - bh / 2) * h,
                    (cx + bw / 2) * w,
                    (cy + bh / 2) * h,
                ]
            )

        gt = torch.tensor(gt, dtype=torch.float32).reshape(-1, 4)

        # Original matching algorithm

        ious = box_iou(predictions, gt)

        matched = set()

        for p in torch.argsort(scores, descending=True):
            candidates = [g for g in range(len(gt)) if g not in matched]

            if not candidates:
                fp += 1
                continue

            best = max(candidates, key=lambda g: ious[p, g].item())

            if ious[p, best] >= IOU:
                tp += 1
                matched.add(best)

            else:
                fp += 1

        fn += len(gt) - len(matched)

        if (index + 1) % 50 == 0 or index + 1 == len(images):
            print(f"Processed {index + 1}/{len(images)}")

    precision = tp / (tp + fp) if tp + fp else 0

    recall = tp / (tp + fn) if tp + fn else 0

    return {
        "Precision (%)": precision * 100,
        "Recall (%)": recall * 100,
        "mAP50 (%)": map50 * 100,
        "mAP50-95 (%)": map5095 * 100,
        "True Positives": tp,
        "False Positives": fp,
        "False Negatives": fn,
        "Average Inference Time (ms)": np.mean(inference_times),
        "Average Latency (ms)": np.mean(latencies),
    }


def main():

    parser = argparse.ArgumentParser(description="Compare thermal UAV detection models")

    parser.add_argument("--data", default=str(DEFAULT_DATA))

    parser.add_argument("--current", default=str(DEFAULT_CURRENT))

    parser.add_argument("--previous", default=str(DEFAULT_PREVIOUS))

    parser.add_argument("--output", default=str(DEFAULT_REPORT))

    parser.add_argument("--device", default=None)

    args = parser.parse_args()

    data = Path(args.data).resolve()

    current = Path(args.current).resolve()

    previous = Path(args.previous).resolve()

    report_path = Path(args.output).resolve()

    for path in (data, current, previous):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    device = args.device

    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"

    if str(device).lower() != "cpu":
        if not str(device).isdigit():
            parser.error("Use --device cpu or a single GPU index.")

        if not torch.cuda.is_available():
            parser.error("CUDA is not available.")

        if int(device) >= torch.cuda.device_count():
            parser.error("Requested GPU does not exist.")

    dataset = load_test_images(data)

    # Preserve the original comparison image extensions.

    images = [
        path for path in dataset if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    if not images:
        raise RuntimeError("No test images found.")

    models = {"Current": current, "Previous": previous}

    print(f"Test images: {len(images)}")
    print(f"Device: {device}")
    print(f"Resolution: {IMGSZ}")
    print(f"Confidence: {CONF}")
    print(f"Matching IoU: {IOU}")

    results = {}

    for name, weights in models.items():
        print(f"\nEvaluating {name} model...")
        print(f"Weights: {weights.name}")

        results[name] = evaluate(weights, data, images, device)

    report = pd.DataFrame(results).round(4)

    print("\nMODEL COMPARISON REPORT\n")

    print(report.to_string())

    report_path.parent.mkdir(parents=True, exist_ok=True)

    report.to_csv(report_path, index_label="Metric")

    print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()