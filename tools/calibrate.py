#!/usr/bin/env python
"""One-time calibration: image -> belt-plane homography + regions.

Automatic (ArUco markers at the positions listed in config.yaml `aruco.markers`):
    python tools/calibrate.py --source 0
    python tools/calibrate.py --source data/videos/sim_full.mp4 --frame 10

Manual (click 4 points whose belt-plane coordinates you measured with a tape):
    python tools/calibrate.py --source 0 --manual --world "0,0;1000,0;1000,400;0,400"

Then a rectified top-down preview is saved (and shown unless --no-show) with the
belt band, speed lane and counting line from config.yaml `geometry`, so you can
check them and edit the config if needed. Check the scale by placing a ruler on
the belt: --check "x1,y1;x2,y2;length_mm" reports the measured length of two
clicked/known image points.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyor.calibration import Calibration, calibrate_from_aruco, detect_aruco_centres  # noqa: E402
from conveyor.config import load_config  # noqa: E402


def grab_frame(source, index: int) -> np.ndarray:
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {source}")
    frame = None
    for _ in range(max(1, index + 1)):
        ok, f = cap.read()
        if not ok:
            break
        frame = f
    cap.release()
    if frame is None:
        raise SystemExit("could not read a frame")
    return frame


def click_points(frame, n=4, title="click 4 points (in the order given by --world), Enter when done"):
    pts = []
    disp = frame.copy()

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            pts.append((x, y))
            cv2.circle(disp, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(disp, str(len(pts)), (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_mouse)
    while True:
        cv2.imshow(title, disp)
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 10) and len(pts) == n:
            break
        if k == 27:
            raise SystemExit("cancelled")
    cv2.destroyWindow(title)
    return np.array(pts, dtype=np.float64)


def preview(calib: Calibration, frame: np.ndarray) -> np.ndarray:
    rect = calib.warp(frame)
    k = calib.mm_per_px
    L = calib.canvas_length_mm
    for (y0, y1), col in ((calib.belt_y_mm, (0, 255, 0)), (calib.lane_y_mm, (255, 255, 0))):
        cv2.rectangle(rect, (0, int(y0 / k)), (int(L / k) - 1, int(y1 / k)), col, 1)
    x = int(calib.count_line_x_mm / k)
    cv2.line(rect, (x, 0), (x, rect.shape[0]), (0, 220, 255), 2)
    for xx in (calib.entry_x_mm, calib.exit_x_mm):
        cv2.line(rect, (int(xx / k), 0), (int(xx / k), rect.shape[0]), (128, 128, 128), 1)
    # 100 mm grid ticks to eyeball the scale
    for gx in range(0, int(L) + 1, 100):
        cv2.line(rect, (int(gx / k), 0), (int(gx / k), 6), (255, 255, 255), 1)
    return rect


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=None)
    ap.add_argument("--frame", type=int, default=5, help="which frame of the source to use")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="calibration file (default from config)")
    ap.add_argument("--manual", action="store_true", help="click points instead of ArUco")
    ap.add_argument("--world", default=None, help='belt-plane mm of clicked points: "x,y;x,y;x,y;x,y"')
    ap.add_argument("--image-points", default=None, help='image px instead of clicking: "u,v;u,v;..."')
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--preview", default="out/calibration_preview.png")
    args = ap.parse_args()

    cfg = load_config(args.config)
    geometry = cfg["geometry"]
    source = args.source if args.source is not None else cfg.get("source", 0)
    frame = grab_frame(source, args.frame)
    h, w = frame.shape[:2]

    if args.manual or args.image_points:
        if not args.world:
            raise SystemExit("--world is required for manual calibration")
        world = np.array([[float(v) for v in p.split(",")] for p in args.world.split(";")])
        if args.image_points:
            img = np.array([[float(v) for v in p.split(",")] for p in args.image_points.split(";")])
        else:
            img = click_points(frame, len(world))
        calib = Calibration.from_points(img, world, geometry, image_size=(w, h))
    else:
        ar = cfg["aruco"]
        markers = {int(k): v for k, v in ar["markers"].items()}
        found = detect_aruco_centres(frame, ar["dictionary"])
        print(f"ArUco markers found: {sorted(found)}")
        calib = calibrate_from_aruco(frame, markers, geometry, ar["dictionary"])

    out = Path(args.out or cfg.get("calibration_file", "calibration.yaml"))
    calib.save(out)
    print(f"saved {out}: reprojection error {calib.reprojection_error_mm:.2f} mm, "
          f"rectified canvas {calib.rect_size[0]}x{calib.rect_size[1]} px at {calib.mm_per_px} mm/px")
    pv = preview(calib, frame)
    Path(args.preview).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.preview, pv)
    print(f"preview written to {args.preview}")
    if not args.no_show:
        cv2.imshow("rectified belt (check regions; edit config.yaml geometry if needed)", pv)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
