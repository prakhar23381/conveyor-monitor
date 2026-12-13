#!/usr/bin/env python
"""Site-specific distillation: open-vocabulary teacher -> small fast student.

The prompt-free YOLOE teacher works on objects it was never trained on, but runs
at ~10 FPS on a laptop. For a fixed site, record some footage, let the teacher
(with all the belt-plane filtering of the image_seg detector) label it, and train
a YOLO11n-seg student on those labels. The student then runs at full frame rate.

Only frames before --split-s of each clip are used, so the later part of every
clip stays unseen for evaluation.

    python tools/distill.py --configs configs/real_parcels.yaml configs/real_baggage.yaml \\
        --split-s 10 37 --every 2 3 --out data/distill
    python tools/train_yolo.py --data data/distill/data.yaml --imgsz 640 --epochs 30 \\
        --out models/site_student_seg.pt
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyor.calibration import Calibration  # noqa: E402
from conveyor.config import load_config, section  # noqa: E402
from conveyor.detect import DetectContext, make_detector  # noqa: E402
from conveyor.stabilize import Stabilizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--split-s", nargs="+", type=float, required=True, help="use frames before this time (per config)")
    ap.add_argument("--every", nargs="+", type=int, default=[2])
    ap.add_argument("--max-h", type=float, default=0.55, help="drop labels taller than this fraction of the image")
    ap.add_argument("--max-area", type=float, default=0.25, help="drop labels whose box covers more than this")
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--out", default="data/distill")
    args = ap.parse_args()
    out = Path(args.out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    random.seed(0)
    n_img = n_obj = 0
    for ci, cfg_path in enumerate(args.configs):
        cfg = load_config(cfg_path)
        calib = Calibration.load(cfg["calibration_file"])
        stab = Stabilizer(section(cfg, "stabilize"), calib)
        det = make_detector(section(cfg, "detector"), calib)
        split = args.split_s[min(ci, len(args.split_s) - 1)]
        every = args.every[min(ci, len(args.every) - 1)]
        cap = cv2.VideoCapture(cfg["source"])
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        name = Path(cfg_path).stem
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok or i / fps >= split:
                break
            g = stab.align(frame)
            if i % every == 0:
                det.detect(calib.warp(g), DetectContext(frame=g))
                h, w = g.shape[:2]
                lines = []
                for poly, _s, _n in det.last_raw:
                    p = np.asarray(poly, np.float64)
                    if len(p) < 3:
                        continue
                    bw, bh = np.ptp(p[:, 0]) / w, np.ptp(p[:, 1]) / h
                    if bh > args.max_h or bw * bh > args.max_area:
                        continue        # teacher mistakes: people walking past, surface regions
                    p[:, 0] = np.clip(p[:, 0] / w, 0, 1)
                    p[:, 1] = np.clip(p[:, 1] / h, 0, 1)
                    lines.append("0 " + " ".join(f"{v:.5f}" for v in p.reshape(-1)))
                split_name = "val" if random.random() < args.val_frac else "train"
                stem = f"{name}_{i:05d}"
                cv2.imwrite(str(out / "images" / split_name / f"{stem}.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (out / "labels" / split_name / f"{stem}.txt").write_text("\n".join(lines))
                n_img += 1
                n_obj += len(lines)
            i += 1
        print(f"{name}: frames < {split}s every {every} -> done")
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: object\n")
    print(f"{n_img} images, {n_obj} objects -> {out}/data.yaml")


if __name__ == "__main__":
    main()
