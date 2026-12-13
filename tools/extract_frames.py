#!/usr/bin/env python
"""Extract *rectified* belt frames for labelling, optionally with draft labels.

The detector runs on the rectified (top-down) belt image, so training images
are rectified the same way. With --autolabel, the classical detector writes
draft YOLO-seg polygons, so labelling becomes reviewing and correcting in
CVAT / Roboflow / Label Studio rather than drawing from scratch.

    python tools/extract_frames.py --videos data/videos/run1.mp4 data/videos/run2.mp4 \
        --out data/dataset --every 10 --autolabel --hard-extra 0.3

Frames are split into train/val/test **by video** (no near-duplicate leakage):
the last video goes to val, unless --split-ratio is used for a single video.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyor.calibration import Calibration  # noqa: E402
from conveyor.config import load_config, section  # noqa: E402
from conveyor.detect import DetectContext  # noqa: E402
from conveyor.detect.classical import ClassicalDetector  # noqa: E402
from conveyor.preprocess import Preprocessor  # noqa: E402


def polygon_line(contour_px: np.ndarray, w: int, h: int, cls: int = 0) -> str:
    c = cv2.approxPolyDP(contour_px.astype(np.float32).reshape(-1, 1, 2), 1.0, True).reshape(-1, 2)
    if len(c) < 3:
        return ""
    norm = np.clip(c / np.array([w, h]), 0, 1)
    return f"{cls} " + " ".join(f"{v:.5f}" for v in norm.ravel())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", default="data/dataset")
    ap.add_argument("--calib", default="calibration.yaml")
    ap.add_argument("--config", default=None)
    ap.add_argument("--every", type=int, default=10, help="take every N-th frame")
    ap.add_argument("--autolabel", action="store_true", help="write draft labels from the classical detector")
    ap.add_argument("--hard-extra", type=float, default=0.0,
                    help="extra sampling probability for frames with many/touching detections")
    ap.add_argument("--split", choices=["by-video", "ratio"], default="by-video")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    calib = Calibration.load(args.calib)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    n_total = 0
    for vi, vpath in enumerate(args.videos):
        cap = cv2.VideoCapture(vpath)
        pre = Preprocessor(section(cfg, "preprocess"), calib)
        det = ClassicalDetector(section(cfg, "detector", "classical"), section(cfg, "detector"), calib)
        stem = Path(vpath).stem
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rect = calib.warp(frame)
            p = pre.process(rect)
            dets = det.detect(p.bgr, DetectContext(lighting_jump=p.jump)) if args.autolabel or args.hard_extra else []
            touching = any(
                a is not b and not (a.box_px[2] < b.box_px[0] or b.box_px[2] < a.box_px[0]
                                    or a.box_px[3] < b.box_px[1] or b.box_px[3] < a.box_px[1])
                for a in dets for b in dets)
            take = i % args.every == 0 or (args.hard_extra and touching and rng.random() < args.hard_extra)
            if take:
                if args.split == "by-video":
                    split = "val" if (len(args.videos) > 1 and vi == len(args.videos) - 1) else "train"
                else:
                    split = "val" if rng.random() < args.val_frac else "train"
                name = f"{stem}_{i:06d}"
                cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), rect, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if args.autolabel:
                    h, w = rect.shape[:2]
                    lines = [polygon_line(d.contour_px, w, h) for d in dets if d.contour_px is not None]
                    (out / "labels" / split / f"{name}.txt").write_text("\n".join(l for l in lines if l))
                n_total += 1
            i += 1
        cap.release()
        print(f"{vpath}: {i} frames read")

    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: object\n")
    print(f"wrote {n_total} images to {out} (labels: {'draft from classical detector' if args.autolabel else 'none'})")
    if args.autolabel:
        print("Review and correct the draft labels before training (missed and merged objects!).")


if __name__ == "__main__":
    main()
