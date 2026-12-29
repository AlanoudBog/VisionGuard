#!/usr/bin/env python3
"""Run VisionGuard YOLO11n inference on an image, folder, or video."""
import argparse
from pathlib import Path
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description="VisionGuard steel surface defect detector")
    parser.add_argument("--weights", required=True, help="Path to trained best.pt weights")
    parser.add_argument("--source", required=True, help="Image, directory, video, or webcam index")
    parser.add_argument("--conf", type=float, default=0.15, help="Confidence threshold (default: 0.15, cost-analysis choice)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", default="runs/visionguard")
    parser.add_argument("--name", default="predict")
    parser.add_argument("--device", default=None, help="e.g. 0 or cpu")
    return parser.parse_args()

def main():
    args = parse_args()
    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")
    model = YOLO(str(weights))
    model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name,
        device=args.device,
        save=True,
        save_txt=True,
        save_conf=True,
        exist_ok=True,
    )

if __name__ == "__main__":
    main()
