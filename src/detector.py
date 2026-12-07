from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

WEIGHTS = ROOT / "weights" / "thermal_uav_26n.pt"
OUTPUTS = ROOT / "outputs"

IMAGE_SIZE = 960
IMAGE_CONF = 0.3
VIDEO_CONF = 0.1

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm", ".m4v"}


def detect(source, conf=None, device=None):

    source = Path(source).resolve()

    if not source.is_file():
        raise FileNotFoundError(f"Source not found: {source}")

    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Model weights not found: {WEIGHTS}")

    # Automatically select the inference device
    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"

    # Identify the input type
    is_video = source.suffix.lower() in VIDEO_EXTENSIONS

    # Select the default confidence threshold
    if conf is None:
        conf = VIDEO_CONF if is_video else IMAGE_CONF

    if not 0 <= conf <= 1:
        raise ValueError("Confidence must be between 0 and 1.")

    # Load the trained model
    model = YOLO(str(WEIGHTS))

    print(f"Model: {WEIGHTS.name}")
    print(f"Device: {device}")
    print(f"Source: {source}")
    print(f"Resolution: {IMAGE_SIZE}")
    print(f"Confidence threshold: {conf}")

    if is_video:
        print("Mode: Video tracking")
        print("Tracker: BoT-SORT")

        results = model.track(
            source=str(source),
            tracker="botsort.yaml",
            persist=True,
            imgsz=IMAGE_SIZE,
            conf=conf,
            device=device,
            save=True,
            show=False,
            show_labels=True,
            show_conf=False,
            show_boxes=True,
            project=str(OUTPUTS),
            name="tracking",
            exist_ok=False,
            stream=True,
            verbose=False,
        )

    else:
        print("Mode: Image detection")

        results = model.predict(
            source=str(source),
            imgsz=IMAGE_SIZE,
            conf=conf,
            device=device,
            save=True,
            show=False,
            show_labels=True,
            show_conf=True,
            show_boxes=True,
            project=str(OUTPUTS),
            name="detection",
            exist_ok=False,
            stream=True,
            verbose=False,
        )

    processed = 0
    save_dir = None

    for result in results:
        processed += 1
        save_dir = result.save_dir

        if is_video:
            if processed % 30 == 0:
                print(f"Processed {processed} frames", end="\r", flush=True)

        else:
            print(f"Detected {len(result.boxes)} drone(s)")

    print("\nProcessing complete.")
    print(f"Frames/images processed: {processed}")
    print(f"Output directory: {save_dir}")