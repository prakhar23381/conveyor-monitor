#!/usr/bin/env python
"""Make a stop / slow-down / lighting test clip out of real footage.

Free conveyor footage never shows the belt stopping, so the events the task asks
about are injected into a real clip by editing its timeline, and the ground truth
is remapped to match:

  * slow:A-B:k  play source frames A..B at 1/k speed: k-1 new frames are synthesised
                between each pair by motion-compensated interpolation (ffmpeg
                minterpolate), so the belt slows down smoothly instead of stuttering
  * stutter:A-B:k  same, but by repeating frames (a jerky belt)
  * hold:F:N    repeat source frame F for N frames (belt and objects stopped;
                the camera is frozen too, as a fixed CCTV camera would be)
  * play:A-B    play source frames A..B normally (B may be "end")
  * light:T0-T1:g   multiply brightness by g between output times T0 and T1 (s),
                    with a 0.1 s ramp (a light switching off)

    python tools/perturb.py --src data/real/clips/parcels.mp4 \\
        --gt data/real/ground_truth/parcels.json \\
        --ops "play:0-179,slow:180-224:2,hold:224:75,play:225-end" \\
        --light "15.0-17.5:0.45" \\
        --out data/real/clips/parcels_perturbed.mp4 \\
        --gt-out data/real/ground_truth/parcels_perturbed.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_ops(spec: str, n_frames: int):
    """Return the list of source frame indices for each output frame, and the per-output-frame
    belt rate (1 = normal, 1/k = slowed, 0 = stopped)."""
    order, rate = [], []
    for op in spec.split(","):
        kind, rest = op.split(":", 1)
        if kind == "play":
            a, b = rest.split("-")
            b = n_frames - 1 if b == "end" else int(b)
            for f in range(int(a), b + 1):
                order.append(f)
                rate.append(1.0)
        elif kind in ("slow", "stutter"):
            rng, k = rest.rsplit(":", 1)
            a, b = (int(v) for v in rng.split("-"))
            for f in range(a, b + 1):
                for j in range(int(k)):
                    # slow: fractional source index (interpolated frame); stutter: repeat
                    order.append(f + j / int(k) if kind == "slow" else f)
                    rate.append(1.0 / int(k))
        elif kind == "hold":
            f, n = (int(v) for v in rest.split(":"))
            for _ in range(n):
                order.append(f)
                rate.append(0.0)
        else:
            raise ValueError(f"unknown op {kind}")
    return order, rate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--ops", required=True)
    ap.add_argument("--light", default="", help='"t0-t1:gain[,t0-t1:gain]" in output seconds')
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt-out", required=True)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    order, rate = parse_ops(args.ops, len(frames))
    lights = []
    for item in filter(None, args.light.split(",")):
        rng, g = item.split(":")
        t0, t1 = (float(v) for v in rng.split("-"))
        lights.append((t0, t1, float(g)))

    h, w = frames[0].shape[:2]
    # synthesise the in-between frames for "slow" segments
    interp: dict[float, np.ndarray] = {}
    for op in args.ops.split(","):
        kind, rest = op.split(":", 1)
        if kind != "slow":
            continue
        rng, k = rest.rsplit(":", 1)
        a, b = (int(v) for v in rng.split("-"))
        k = int(k)
        import subprocess, tempfile
        with tempfile.TemporaryDirectory() as td:
            seg = f"{td}/seg.mp4"
            wr0 = cv2.VideoWriter(seg, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for f in range(a, b + 2):
                wr0.write(frames[min(f, len(frames) - 1)])
            wr0.release()
            out_i = f"{td}/interp.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", seg, "-vf",
                            f"minterpolate=fps={fps * k}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
                            "-c:v", "libx264", "-crf", "16", out_i], check=True)
            c2 = cv2.VideoCapture(out_i)
            i = 0
            while True:
                ok, fr = c2.read()
                if not ok:
                    break
                interp[round(a + i / k, 4)] = fr
                i += 1
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(Path(args.out).with_suffix(".tmp.mp4"))
    wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i, f in enumerate(order):
        t = i / fps
        gain = 1.0
        for t0, t1, g in lights:
            ramp = 0.1
            if t0 - ramp <= t <= t1 + ramp:
                a = np.clip(min(t - (t0 - ramp), (t1 + ramp) - t) / ramp, 0, 1)
                gain = 1.0 + a * (g - 1.0)
        img = interp.get(round(f, 4)) if isinstance(f, float) and not float(f).is_integer() else None
        if img is None:
            img = frames[int(f)]
        if gain != 1.0:
            img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        wr.write(img)
    wr.release()
    import subprocess
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p",
                    args.out], check=True)
    Path(tmp).unlink()

    # remap ground truth: a crossing at source time ts happens at the first output frame
    # that shows a source frame at or after ts
    gt = json.load(open(args.gt))
    src_t = np.array(order) / fps
    new = []
    for c in gt["crossings"]:
        idx = int(np.argmax(src_t >= c["t"])) if np.any(src_t >= c["t"]) else None
        if idx is None:
            continue
        c2 = dict(c)
        c2["t"] = round(idx / fps, 3)
        c2["t_source"] = c["t"]
        new.append(c2)
    rate = np.array(rate)
    stops, t_start = [], None
    for i, r in enumerate(rate):
        if r == 0 and t_start is None:
            t_start = i / fps
        if r != 0 and t_start is not None:
            stops.append([round(t_start, 3), round(i / fps, 3)])
            t_start = None
    slow = []
    s0 = None
    for i, r in enumerate(rate):
        if 0 < r < 1 and s0 is None:
            s0 = i / fps
        if (r == 1 or r == 0) and s0 is not None:
            slow.append([round(s0, 3), round(i / fps, 3)])
            s0 = None
    out = {
        "clip": args.out,
        "derived_from": args.gt,
        "ops": args.ops,
        "light": args.light,
        "crossings": new,
        "final_count": len(new),
        "stops": stops,
        "slow_segments": slow,
        "belt_rate": {"t": [round(i / fps, 4) for i in range(len(rate))], "rate": rate.tolist()},
        "notes": "Belt speed ground truth is relative: rate x the source clip's belt speed "
                 "(stop segments are exactly 0).",
    }
    json.dump(out, open(args.gt_out, "w"), indent=1)
    print(f"wrote {args.out} ({len(order)} frames, {len(order) / fps:.1f} s), {len(new)} crossings, "
          f"stops {stops}, slow {slow}")


if __name__ == "__main__":
    main()
