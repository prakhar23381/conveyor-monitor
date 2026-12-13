#!/usr/bin/env python
"""Hand-annotate ground truth for a recorded video (counts, belt timing, stops).

    python tools/annotate_gt.py --video data/videos/S5.mp4 --gt data/ground_truth/S5.json

The counting line from the calibration is drawn on the video. Keys:
  space        play / pause                   , / .   step one frame back / forward
  [ / ]        slow down / speed up playback
  c            an object's centre crosses the line downstream   (+1)
  r            an object crosses back upstream                  (-1)
  m            belt marker passes the first timing mark; press m again at the second mark
               (--marker-distance mm apart) to log a belt-speed measurement
  s / g        belt stops / belt starts again
  u            undo the last annotation
  q            save and quit
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyor.calibration import Calibration  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--calib", default="calibration.yaml")
    ap.add_argument("--marker-distance", type=float, default=1000.0)
    args = ap.parse_args()

    calib = Calibration.load(args.calib) if Path(args.calib).exists() else None
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ann: list[dict] = []
    idx, playing, delay = 0, False, int(1000 / fps)

    def frame_at(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        return f if ok else None

    img = frame_at(0)
    while True:
        if playing:
            ok, nxt = cap.read()
            if not ok:
                playing = False
            else:
                img, idx = nxt, idx + 1
        disp = img.copy()
        if calib is not None:
            by0, by1 = calib.belt_y_mm
            p = np.round(calib.mm_to_image([[calib.count_line_x_mm, by0], [calib.count_line_x_mm, by1]])).astype(int)
            cv2.line(disp, tuple(p[0]), tuple(p[1]), (0, 220, 255), 2)
        t = idx / fps
        n = sum(a.get("direction", 0) for a in ann if a["kind"] == "cross")
        cv2.putText(disp, f"t={t:7.2f}s frame {idx}/{frames}  count={n}  {'PLAY' if playing else 'PAUSE'}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("annotate", disp)
        k = cv2.waitKey(delay if playing else 30) & 0xFF
        if k == ord("q"):
            break
        if k == ord(" "):
            playing = not playing
        elif k in (ord("."), ord(",")):
            playing = False
            idx = max(0, min(frames - 1, idx + (1 if k == ord(".") else -1)))
            img = frame_at(idx)
        elif k == ord("["):
            delay = min(500, delay * 2)
        elif k == ord("]"):
            delay = max(1, delay // 2)
        elif k == ord("c"):
            ann.append({"kind": "cross", "t": t, "direction": 1})
        elif k == ord("r"):
            ann.append({"kind": "cross", "t": t, "direction": -1})
        elif k == ord("m"):
            ann.append({"kind": "marker", "t": t})
        elif k == ord("s"):
            ann.append({"kind": "stop", "t": t})
        elif k == ord("g"):
            ann.append({"kind": "go", "t": t})
        elif k == ord("u") and ann:
            ann.pop()
    cv2.destroyAllWindows()

    crossings = [{"t": a["t"], "direction": a["direction"]} for a in ann if a["kind"] == "cross"]
    markers = [a["t"] for a in ann if a["kind"] == "marker"]
    belt_checks = [{"t0": markers[i], "t1": markers[i + 1],
                    "v_mm_s": args.marker_distance / (markers[i + 1] - markers[i])}
                   for i in range(0, len(markers) - 1, 2) if markers[i + 1] > markers[i]]
    stops, s0 = [], None
    for a in ann:
        if a["kind"] == "stop":
            s0 = a["t"]
        elif a["kind"] == "go" and s0 is not None:
            stops.append([s0, a["t"]])
            s0 = None
    gt = {"video": args.video, "fps": fps, "final_count": int(sum(c["direction"] for c in crossings)),
          "crossings": crossings, "belt_checks": belt_checks, "stops": stops, "annotations": ann}
    Path(args.gt).parent.mkdir(parents=True, exist_ok=True)
    Path(args.gt).write_text(json.dumps(gt, indent=1))
    print(f"saved {args.gt}: count={gt['final_count']}, {len(belt_checks)} belt timings, {len(stops)} stops")


if __name__ == "__main__":
    main()
