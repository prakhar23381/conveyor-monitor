#!/usr/bin/env bash
# Build the submission: one zip of the repository (no venv, outputs, big datasets or
# downloaded clips; they are re-created by the scripts) plus the demo video.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-out/submission}
mkdir -p "$OUT"
rm -f "$OUT/conveyor-monitor.zip"
zip -qr "$OUT/conveyor-monitor.zip" . \
  -x ".venv/*" "out/*" "runs/*" ".pytest_cache/*" "*/__pycache__/*" "*.pyc" ".DS_Store" "*/.DS_Store" \
     "data/videos/*" "data/sim_dataset/*" "data/dataset/*" "data/distill/*" \
     "data/real/raw/*" "data/real/clips/*" "yolo11n-seg.pt" "yoloe-*.pt" "mobileclip*" ".claude/*" ".git/*" ".venv"
[ -f out/demo/conveyor_monitor_demo.mp4 ] && cp out/demo/conveyor_monitor_demo.mp4 "$OUT/"
ls -la "$OUT"
unzip -l "$OUT/conveyor-monitor.zip" | tail -1
