#!/usr/bin/env python
"""Run the pipeline on several videos with one or more detectors and compare.

    python tools/benchmark.py --videos sim_full sim_full_s21 sim_stopgo --detectors classical yolo

Each name refers to data/videos/<name>.mp4 with data/ground_truth/<name>.json.
Writes out/bench/<detector>/<video>/ (logs + report.md) and prints a markdown table.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--detectors", nargs="+", default=["classical"])
    ap.add_argument("--out", default="out/bench")
    ap.add_argument("--set", action="append", default=[], help="extra config overrides")
    args = ap.parse_args()

    py = sys.executable
    rows = []
    for det in args.detectors:
        for v in args.videos:
            run = Path(args.out) / det / v
            cmd = [py, "-m", "conveyor", "--source", str(ROOT / "data/videos" / f"{v}.mp4"), "--no-show",
                   "--out", str(run), "--set", f"detector.type={det}"]
            for s in args.set:
                cmd += ["--set", s]
            env = {"PYTHONPATH": str(ROOT / "src")}
            import os
            env = {**os.environ, **env}
            subprocess.run(cmd, cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run([py, str(ROOT / "tools/evaluate.py"), "--run", str(run),
                            "--gt", str(ROOT / "data/ground_truth" / f"{v}.json"), "--plot"],
                           cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            m = json.loads((run / "metrics.json").read_text())
            rows.append((det, v, m))
            print(f"done: {det} / {v}", file=sys.stderr)

    print("| detector | video | count (pred/true) | precision | recall | belt err (median) "
          "| object speed err (median) | proc ms/frame |")
    print("|---|---|---|---|---|---|---|---|")
    for det, v, m in rows:
        print(f"| {det} | {v} | {m['final_count_pred']}/{m['final_count_true']} | {m['precision']:.3f} | "
              f"{m['recall']:.3f} | {m.get('belt_running_median_pct', float('nan')):.2f}% | "
              f"{m.get('obj_speed_live_median_pct', float('nan')):.1f}% | {m.get('proc_ms_mean', float('nan')):.1f} |")


if __name__ == "__main__":
    main()
