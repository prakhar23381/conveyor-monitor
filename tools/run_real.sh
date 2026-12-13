#!/usr/bin/env bash
# Re-run the real-footage results in README.md.
#   1. downloads the two free Pexels clips (if missing) and re-encodes them to 1280x720 @ 30 fps
#   2. builds the perturbed clip (slow-down, stop, lights dimmed) from the parcels clip
#   3. runs the monitor on each clip and scores it against the hand-made ground truth
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export PYTHONPATH=src
mkdir -p data/real/raw data/real/clips
UA="Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"
get() {  # pexels id, output name
  if [ ! -f "data/real/clips/$2.mp4" ]; then
    [ -f "data/real/raw/pexels_$1.mp4" ] || curl -sL -A "$UA" -o "data/real/raw/pexels_$1.mp4" "https://www.pexels.com/download/video/$1/"
    ffmpeg -v error -y -i "data/real/raw/pexels_$1.mp4" -vf scale=1280:720 -r 30 -an -c:v libx264 -crf 27 -preset fast "data/real/clips/$2.mp4"
  fi
}
get 5903898 parcels
get 13876734 baggage
[ -f data/real/clips/parcels_perturbed.mp4 ] || $PY tools/perturb.py --src data/real/clips/parcels.mp4 \
  --gt data/real/ground_truth/parcels.json \
  --ops "play:0-149,slow:150-239:2,play:240-319,hold:319:90,play:320-end" --light "19.0-21.5:0.45" \
  --out data/real/clips/parcels_perturbed.mp4 --gt-out data/real/ground_truth/parcels_perturbed.json
for c in parcels parcels_perturbed baggage; do
  $PY -m conveyor --config configs/real_$c.yaml --no-show --out out/real_$c --save-video out/real_$c/annotated.mp4 | tail -1
  $PY tools/evaluate.py --run out/real_$c --gt data/real/ground_truth/$c.json
done
