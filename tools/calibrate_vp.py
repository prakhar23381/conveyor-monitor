#!/usr/bin/env python
"""Marker-free calibration from the two belt edges (vanishing-point method).

When no ArUco markers or tape measurements are available (e.g. footage from an
existing CCTV camera), the belt plane can still be rectified from what is in
the picture:

  * the two long belt edges are parallel in the world, so they meet at the
    vanishing point v1 of the travel direction;
  * assuming square pixels, a centred principal point, a known focal length
    (``--focal-px``, roughly 0.7 x image width for a phone/CCTV lens at 1x)
    and a level camera (zero roll, so the horizon is horizontal), the
    across-belt vanishing point v2 is the point on the horizon with
    (v1 - c) . (v2 - c) = -f^2;
  * lines from two near-edge points to v2 cut the far edge, giving a world
    rectangle whose aspect ratio follows from K, and the scale from the belt
    width (``--belt-width-mm``).

Each edge is given as two image points "x1,y1;x2,y2". Travel direction is set
with --downstream left|right (where objects go in the image).

    python tools/calibrate_vp.py --source data/real/clips/parcels.mp4 --frame 240 \\
        --far "67,177;1280,300" --near "0,347;1280,650" --focal-px 933 \\
        --belt-width-mm 1000 --downstream left --out data/real/parcels_calib.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibrate import grab_frame, preview  # noqa: E402
from conveyor.calibration import Calibration  # noqa: E402
from conveyor.config import load_config  # noqa: E402


def _line(p, q):
    return np.cross(np.r_[p, 1.0], np.r_[q, 1.0])


def _meet(l1, l2):
    x = np.cross(l1, l2)
    return x[:2] / x[2]


def solve(far, near, f, size, x_range=None):
    w, h = size
    c = np.array([w / 2.0, h / 2.0])
    Lf, Ln = _line(*far), _line(*near)
    v1 = _meet(Lf, Ln)
    hy = v1[1]
    x2 = c[0] + (-f * f - (v1[1] - c[1]) * (hy - c[1])) / (v1[0] - c[0])
    v2 = np.array([x2, hy])
    xs = x_range or (min(near[0][0], near[1][0]), max(near[0][0], near[1][0]))
    def near_at(x):          # point on the near edge with image x
        (x1, y1), (x2_, y2) = near
        return np.array([x, y1 + (y2 - y1) * (x - x1) / (x2_ - x1)])
    N1, N2 = near_at(xs[0]), near_at(xs[1])
    F1, F2 = _meet(_line(N1, v2), Lf), _meet(_line(N2, v2), Lf)
    quad = np.array([F1, F2, N2, N1])            # far-left, far-right, near-right, near-left
    K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])
    Hs, _ = cv2.findHomography(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float), quad)
    Ki = np.linalg.inv(K)
    r1, r2 = Ki @ Hs[:, 0], Ki @ Hs[:, 1]
    aspect = np.linalg.norm(r1) / np.linalg.norm(r2)          # length / width of the rectangle
    n = np.cross(r1, r2)
    nadir = K @ n                                             # image of the point below the camera
    return quad, aspect, v1, v2, nadir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--config", default=None)
    ap.add_argument("--far", required=True, help='far belt edge "x1,y1;x2,y2"')
    ap.add_argument("--near", required=True, help='near belt edge "x1,y1;x2,y2"')
    ap.add_argument("--focal-px", type=float, required=True)
    ap.add_argument("--belt-width-mm", type=float, required=True)
    ap.add_argument("--downstream", choices=["left", "right"], default="right")
    ap.add_argument("--save-ref", default=None, help="also save the frame (stabiliser reference)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--preview", default=None)
    args = ap.parse_args()

    P = lambda s: [np.array([float(v) for v in p.split(",")]) for p in s.split(";")]
    frame = grab_frame(args.source, args.frame)
    h, w = frame.shape[:2]
    quad, aspect, v1, v2, nadir = solve(P(args.far), P(args.near), args.focal_px, (w, h))
    W = args.belt_width_mm
    L = aspect * W
    # world: x along travel (0 = upstream end), y across (0 = far edge)
    if args.downstream == "right":
        world = [[0, 0], [L, 0], [L, W], [0, W]]
    else:
        world = [[L, 0], [0, 0], [0, W], [L, W]]
    cfg = load_config(args.config)
    g = dict(cfg["geometry"])
    calib0 = Calibration.from_points(quad, world, g, image_size=(w, h))
    ground = calib0.image_to_mm([nadir[:2] / nadir[2]])[0]
    print(f"v1={v1.round(1)} v2={v2.round(1)} aspect={aspect:.3f} -> visible length {L:.0f} mm x width {W:.0f} mm")
    print(f"quad (image px): {quad.round(1).tolist()}")
    print(f"camera ground point (belt mm): {ground.round(0).tolist()}")
    g.update(canvas_length_mm=float(round(L)), canvas_width_mm=float(W))
    if "camera_ground_point_mm" in cfg["geometry"] and cfg["geometry"]["camera_ground_point_mm"] == "auto":
        g["camera_ground_point_mm"] = ground.tolist()
    calib = Calibration.from_points(quad, world, g, image_size=(w, h))
    calib.save(args.out)
    print(f"saved {args.out}: rect {calib.rect_size}")
    if args.save_ref:
        Path(args.save_ref).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.save_ref, frame)
    if args.preview:
        Path(args.preview).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.preview, preview(calib, frame))


if __name__ == "__main__":
    main()
