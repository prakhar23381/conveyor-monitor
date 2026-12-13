"""Run the conveyor monitor.

    python -m conveyor --source 0                       # live webcam
    python -m conveyor --source data/videos/sim.mp4 --save-video out/sim.mp4 --no-show
    python -m conveyor --set detector.type=yolo --set counter.mode=gross

Keys (window mode): q / Esc quit, space pause, s save a snapshot.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2

from .calibration import Calibration
from .capture import FrameSource
from .config import load_config, section
from .logging_io import RunLogger
from .pipeline import Pipeline
from .viz import Visualizer


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="conveyor", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="config YAML (default: config.yaml)")
    p.add_argument("--source", default=None, help="webcam index, URL or video file")
    p.add_argument("--calib", default=None, help="calibration YAML")
    p.add_argument("--out", default=None, help="output directory for logs")
    p.add_argument("--save-video", default=None, help="write the annotated video here")
    p.add_argument("--record", default=None, help="also record the raw input here")
    p.add_argument("--no-show", action="store_true", help="do not open a window")
    p.add_argument("--realtime", action="store_true", help="pace file playback in real time")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--dashboard", type=int, default=0, metavar="PORT",
                   help="serve a live web dashboard on this port (e.g. 8000)")
    p.add_argument("--use-config-geometry", action="store_true",
                   help="override the regions stored in the calibration with config.yaml geometry")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. --set detector.type=yolo")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config, args.set)
    out_dir = Path(args.out or section(cfg, "output").get("dir", "out"))
    calib_path = Path(args.calib or cfg.get("calibration_file", "calibration.yaml"))
    if not calib_path.exists():
        raise SystemExit(f"calibration file {calib_path} not found: run tools/calibrate.py first")
    calib = Calibration.load(calib_path)
    if args.use_config_geometry:
        calib = calib.with_geometry(cfg["geometry"])

    cap_cfg = section(cfg, "capture")
    src = FrameSource(args.source if args.source is not None else cfg.get("source", 0),
                      cap_cfg.get("width"), cap_cfg.get("height"), cap_cfg.get("fps"),
                      realtime=args.realtime or cap_cfg.get("realtime", False))
    pipe = Pipeline(cfg, calib)
    out_cfg = section(cfg, "output")
    viz = Visualizer(calib, out_cfg.get("panel_width", 400), out_cfg.get("sparkline_s", 30))
    log = RunLogger(out_dir)
    show = not args.no_show and out_cfg.get("show_window", True)
    save_path = args.save_video or out_cfg.get("save_video")
    writer = raw_writer = None
    wall_times: deque = deque(maxlen=30)
    print(f"source={args.source or cfg.get('source')} live={src.is_live} fps={src.fps:.1f} "
          f"detector={cfg['detector']['type']} rect={calib.rect_size} out={out_dir}")

    dash = None
    if args.dashboard:
        from .dashboard import Dashboard
        dash = Dashboard(args.dashboard)
        print(f"dashboard: {dash.url}")

    paused = False
    n = 0
    last_print = 0.0
    try:
        while True:
            if paused:
                k = cv2.waitKey(30) & 0xFF
                if k == ord(" "):
                    paused = False
                elif k in (ord("q"), 27):
                    break
                continue
            f = src.read()
            if f is None:
                break
            if args.record:
                if raw_writer is None:
                    h, w = f.image.shape[:2]
                    raw_writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), src.fps, (w, h))
                raw_writer.write(f.image)

            r = pipe.process(f.image, f.t)
            now = time.monotonic()
            latency = (now - f.t) * 1000.0 if src.is_live else None
            wall_times.append(now)
            fps = (len(wall_times) - 1) / (wall_times[-1] - wall_times[0]) if len(wall_times) > 1 and wall_times[-1] > wall_times[0] else None

            if dash is not None:
                dash.update(r)
            for e in r.events:
                log.event({"event": e.kind, **e.to_dict()})
            if r.state_changed:
                log.event({"event": "state", "t": r.t, "state": r.state, "belt_mm_s": r.belt.v})
            if r.drift_px is not None and pipe.drift.drifted:
                log.event({"event": "calibration_drift", "t": r.t, "drift_px": r.drift_px})
            log.row({"frame": f.index, "t": f.t, "belt_mm_s": r.belt.v, "belt_raw_mm_s": r.belt.v_raw,
                     "belt_acc": r.belt.a, "belt_conf": r.belt.conf, "belt_source": r.belt.source,
                     "odometry_mm": r.belt.D, "state": r.state, "count": r.count,
                     "n_tracks": len([t for t in r.tracks if t.state != "tentative"]),
                     "n_dets": len(r.detections), "gain": r.pre.gain, "light_jump": int(r.pre.jump),
                     "proc_ms": r.proc_ms, "latency_ms": latency})

            if show or save_path:
                warnings = []
                if pipe.drift.drifted:
                    warnings.append(f"CAMERA MOVED? marker drift {pipe.drift.last_drift_px:.1f}px")
                if not r.stab_ok:
                    warnings.append("STABILISATION LOST: camera moved too much")
                if r.state == "DEGRADED":
                    warnings.append("LOW CONFIDENCE: belt speed held at last good value")
                vis = viz.render(r.frame if r.frame is not None else f.image, r, latency, fps, warnings)
                if save_path:
                    if writer is None:
                        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                        writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*"mp4v"), src.fps,
                                                 (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
                if show:
                    cv2.imshow("conveyor monitor", vis)
                    k = cv2.waitKey(1) & 0xFF
                    if k in (ord("q"), 27):
                        break
                    if k == ord(" "):
                        paused = True
                    if k == ord("s"):
                        cv2.imwrite(str(out_dir / f"snapshot_{f.index:06d}.png"), vis)
            n += 1
            if now - last_print > 2.0:
                last_print = now
                print(f"t={r.t:7.2f}s count={r.count:3d} belt={r.belt.v:7.1f}mm/s {r.state:<12s} "
                      f"tracks={len(r.tracks):2d} | {pipe.prof.summary()}", flush=True)
            if args.max_frames and n >= args.max_frames:
                break
    finally:
        src.release()
        if dash is not None:
            dash.close()
        if writer:
            writer.release()
        if raw_writer:
            raw_writer.release()
        if show:
            cv2.destroyAllWindows()
        c = pipe.counter
        summary = {
            "frames": n, "final_count": c.count, "forward": c.forward, "backward": c.backward,
            "duplicates_suppressed": c.duplicates, "exit_fallback_counts": c.fallbacks,
            "belt_odometry_mm": pipe.belt.D,
            "time_in_state_s": dict(pipe.state.time_in), "stops": pipe.state.stops,
            "stage_ms": pipe.prof.ms, "dropped_frames": src.dropped,
        }
        log.summary(summary)
        log.close()
        print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
