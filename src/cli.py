import argparse
from pathlib import Path

from src.detector import detect

ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser(description="Thermal UAV Detection and Tracking")

    parser.add_argument(
        "--source",
        default=str(ROOT / "assets" / "sample.jpg"),
        help="Path to an image or video",
    )

    parser.add_argument(
        "--conf", type=float, default=None, help="Detection confidence threshold for images and videos (default: 0.30)"
    )

    parser.add_argument(
        "--device", default=None, help="Inference device: cpu or GPU index"
    )

    args = parser.parse_args()

    detect(source=args.source, conf=args.conf, device=args.device)


if __name__ == "__main__":
    main()