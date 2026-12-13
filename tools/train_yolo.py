#!/usr/bin/env python
"""Fine-tune a YOLO instance-segmentation model on rectified belt frames.

    python tools/train_yolo.py --data data/dataset/data.yaml --epochs 100
    python -m conveyor --set detector.type=yolo --set detector.yolo.weights=models/belt_obj_seg.pt

Class-agnostic single class "object": the manager wants a count of items, and
one class generalises to products never seen in training. Heavy photometric
augmentation (brightness, hue, blur) because lighting changes are a known risk.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/dataset/data.yaml")
    ap.add_argument("--model", default="yolo11n-seg.pt", help="pretrained starting point")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="cpu | mps | 0 (default: auto)")
    ap.add_argument("--out", default="models/belt_obj_seg.pt")
    ap.add_argument("--fraction", type=float, default=1.0, help="use this fraction of the training images")
    ap.add_argument("--export-onnx", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO

    device = args.device
    if device is None:
        import torch
        device = "0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    model = YOLO(args.model)
    results = model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=device,
        project="runs/belt", name="seg", exist_ok=True, single_cls=True,
        # photometric robustness (lighting changes, cheap cameras)
        hsv_h=0.02, hsv_s=0.6, hsv_v=0.5,
        # geometric: the view is rectified, so only mild geometric jitter
        degrees=5.0, translate=0.1, scale=0.3, fliplr=0.5, flipud=0.5, mosaic=1.0,
        close_mosaic=5, patience=30, plots=True, fraction=args.fraction,
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, args.out)
    print(f"best weights copied to {args.out}")
    if args.export_onnx:
        YOLO(args.out).export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=True)


if __name__ == "__main__":
    main()
