import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def parse_batch(value):

    number = float(value)

    if number.is_integer():
        return int(number)

    if 0 < number < 1:
        return number

    raise argparse.ArgumentTypeError(
        "Batch must be an integer or a fraction between 0 and 1."
    )


def main():

    parser = argparse.ArgumentParser(description="Train the thermal UAV detector")

    parser.add_argument("--data", required=True, help="Path to dataset YAML")

    parser.add_argument("--model", default="yolo26n.pt", help="Initial model weights")

    parser.add_argument("--epochs", type=int, default=100)

    parser.add_argument("--imgsz", type=int, default=960)

    parser.add_argument("--batch", type=parse_batch, default=None)

    parser.add_argument("--device", default=None)

    parser.add_argument("--workers", type=int, default=None)

    parser.add_argument("--cache", choices=["ram", "disk", "none"], default="ram")

    args = parser.parse_args()

    data = Path(args.data).resolve()

    if not data.is_file():
        parser.error(f"Dataset configuration not found: {data}")

    device = args.device

    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"

    is_cpu = str(device).lower() == "cpu"

    batch = args.batch

    if batch is None:
        batch = 4 if is_cpu else 0.85

    workers = args.workers

    if workers is None:
        workers = 0 if is_cpu else 16

    cache = False if args.cache == "none" else args.cache

    print(f"Dataset: {data}")
    print(f"Device: {device}")
    print(f"Batch: {batch}")
    print(f"Workers: {workers}")
    print(f"Image size: {args.imgsz}")

    model = YOLO(args.model)

    results = model.train(
        # Dataset and training duration
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        # Hardware settings
        device=device,
        workers=workers,
        cache=cache,
        amp=not is_cpu,
        # Optimizer
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        cos_lr=False,
        # Loss weights
        box=7.5,
        cls=0.5,
        dfl=1.5,
        nbs=64,
        # Training configuration
        pretrained=True,
        freeze=None,
        patience=25,
        seed=42,
        deterministic=True,
        rect=False,
        fraction=1.0,
        multi_scale=0.0,
        dropout=0.0,
        # Online augmentation
        mosaic=1.0,
        close_mosaic=10,
        scale=0.5,
        translate=0.1,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        erasing=0.4,
        # Validation
        val=True,
        split="val",
        max_det=300,
        # Output configuration
        save=True,
        plots=True,
        project=str(ROOT / "runs" / "training"),
        name="thermal_uav_26n",
        exist_ok=False,
    )

    print(f"\nTraining complete: {results.save_dir}")


if __name__ == "__main__":
    main()