# Conveyor Monitor

Real-time monitoring of a conveyor belt from one fixed, off-angle CCTV camera.
It reports three live numbers:

1. **Objects passed**: count at a virtual line, each physical object once.
2. **Speed of each object**: mm/s, measured from its own motion, so slipping or stuck objects show up.
3. **Belt speed**: mm/s and m/min, including a confident **0.0** when the belt stops.

It is built to cope with what happens on a real line: objects touching, uneven spacing and bursts,
the belt slowing, stopping, restarting and reversing, lights switching, moving shadows, hands
reaching in, and frame-rate jitter.

See [PLAN.md](PLAN.md) for the full design rationale.

## Results

### Real footage

No public video dataset of conveyors with ground truth was found, so two free, unedited Pexels
clips were used: a parcel sorting belt (handheld, low oblique angle) and an airport baggage
belt (handheld with strong drift, people walking past). Both were re-encoded to
1280x720 @ 30 fps to look like CCTV. Every crossing of the count line was **counted by hand**
from stabilised frames (`data/real/ground_truth/*.json`). Neither clip has the belt stopping, so
a third clip was made from the parcel footage (`tools/perturb.py`) with a smooth 50% slow-down
(motion-interpolated frames), a 3 s full stop and the lights dimmed to 45%.

| clip | length | count (pred / true) | precision | recall | belt speed | stop / restart detected after | object speed vs hand measurement |
|---|---|---|---|---|---|---|---|
| parcels (touching parcels, tall boxes) | 20 s | **9 / 9** | 1.00 | 1.00 | 144 mm/s, sd 16 | no stop in clip | 142 mm/s vs 143-155 mm/s by hand |
| parcels + slow-down, stop, lights dimmed | 26 s | **9 / 9** | 1.00 | 1.00 | slow-down read as 74 mm/s (true 72) | 0.1 s / 0.3 s | - |
| airport baggage (people walking past, gaps) | 74 s | **21 / 21** | 1.00 | 1.00 | 440 mm/s (typical for a carousel) | no stop in clip | 450-500 mm/s, agrees with belt |

![belt speed on the perturbed real clip](results/real_parcels_perturbed_belt.png)

Detector on real footage: prompt-free **YOLOE-11s-seg** (open vocabulary, no training), run on the
camera image and mapped onto the belt plane. About 70 ms per frame for the model on an Apple
M1, so 8-12 FPS end to end. In live mode the capture thread always hands over the newest frame,
so the readings stay current and only the update rate drops. A YOLO11n-seg student distilled
from it on the first half of each clip runs about 2.5x faster (see *Real-time on real
footage* below).

Caveats, stated plainly:

* Two clips and 30 crossings is a small test set; the stop/slow-down events are edits of
  real footage, not a real belt stopping.
* Absolute mm/s on these clips rest on assumed sizes (a 1.0 m wide parcel belt, a 75 cm
  suitcase), so they could be off by 10-20% in scale. The *relative* numbers (object vs belt,
  slow-down ratio, the 0 when stopped) do not depend on that.
* While building this, the real clips exposed bugs the simulator never showed. Fixing them
  changed the code, so these clips were also used for tuning (see *What real footage changed*).

Full reports: `results/real_*.md`. Reproduce: `./tools/run_real.sh` downloads the clips, builds the perturbed one, runs the monitor
and scores it.

#### Real-time on real footage

YOLOE is general-purpose and slow (~115 ms per frame for detection on an M1). For a fixed site,
`tools/distill.py` uses it as a teacher: it labels frames from the **first part** of each clip
(parcels t < 10 s, baggage t < 37 s), and a YOLO11n-seg student (2.8 M parameters) is trained
on those labels (`tools/train_yolo.py`, 30 epochs, mask mAP50 0.945 on held-out frames). The
student is scored only on the **rest** of each clip, which it never saw:

| clip, held-out part | teacher (YOLOE-11s) | student (YOLO11n) | time per frame, teacher -> student |
|---|---|---|---|
| parcels, t >= 10 s | 4 / 4 | **4 / 4**, P 1.00 R 1.00 | 143 ms -> **57 ms** (about 7 -> 17 FPS) |
| baggage, t >= 37 s | 12 / 12 | **9 / 12**, P 1.00 R 0.75 | 176 ms -> **68 ms** (about 6 -> 15 FPS) |

The student has no false counts. On baggage it misses three bags, two of them partly hidden
behind other bags or people, so it needs more (or more varied) labelled frames than one minute
of one camera provides. The practical setup: run the teacher while commissioning a site, then
switch to the student once it matches the teacher on fresh footage
(`configs/real_*_student.yaml`, weights in `models/site_student_seg.pt`).

### Simulated stress test

Three **simulated** off-angle CCTV videos (`tools/simulate.py`) with exact ground truth: 60 s
with speed ramps, a 4 s stop, a reversal, touching objects, bursts, a slipping can, hands placing
and removing objects, lights switched off and a moving shadow; a second random seed with
different objects; and a stop-and-go profile.

| detector | video | count (pred / true) | precision | recall | belt speed error (median) | object speed error (median) | ms / frame (M1) |
|---|---|---|---|---|---|---|---|
| classical | full scenario | 25 / 26 | 1.000 | 0.962 | 0.10% | 1.0% | 15 |
| classical | full, unseen seed | 22 / 26 | 1.000 | 0.815 | 0.10% | 0.8% | 15 |
| classical | stop and go | 14 / 14 | 1.000 | 1.000 | 0.08% | 0.9% | 16 |
| YOLO11n-seg | full scenario | 26 / 26 | 1.000 | 1.000 | 0.10% | 0.7% | 40 |
| YOLO11n-seg | full, unseen seed | 26 / 26 | 1.000 | 1.000 | 0.10% | 0.8% | 40 |
| YOLO11n-seg | stop and go | 14 / 14 | 1.000 | 1.000 | 0.08% | 0.9% | 40 |

Stops are reported as 0.0 mm/s with no measurable delay, restarts within 0.3 s.
The classical detector's misses are all near-black or belt-coloured objects (they look like
shadow or belt). This YOLO-seg was trained on simulated scenes from *different* seeds with
randomised camera angles, so it is for the simulator only.

Reproduce: `python tools/benchmark.py --videos sim_full sim_full_s21 sim_stopgo --detectors classical yolo`

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. one-time calibration (ArUco markers at the positions given in config.yaml)
python tools/calibrate.py --source 0

# 2. run live (webcam 0) or on a file
python -m conveyor --source 0                         # needs PYTHONPATH=src, or: pip install -e .
python -m conveyor --source data/videos/run.mp4 --save-video out/run_annotated.mp4

# 3. evaluate a run against ground truth
python tools/evaluate.py --run out --gt data/ground_truth/run.json --plot
```

Try it without a camera: the simulator renders an off-angle CCTV scene with exact ground truth.

```bash
python tools/simulate.py --out data/videos/sim_full.mp4 --gt data/ground_truth/sim_full.json
python tools/calibrate.py --source data/videos/sim_full.mp4 --no-show
PYTHONPATH=src python -m conveyor --source data/videos/sim_full.mp4 --out out/sim_full \
    --save-video out/sim_full/annotated.mp4
python tools/evaluate.py --run out/sim_full --gt data/ground_truth/sim_full.json --plot
```

Real footage (the results above):

```bash
./tools/run_real.sh                                   # download, run, score all three real clips
PYTHONPATH=src python -m conveyor --config configs/real_baggage.yaml   # watch one live
```

Add `--dashboard 8000` for a live web page with the three numbers (http://localhost:8000).
Keys in the live window: `q` quit, `space` pause, `s` snapshot.
Any config value can be overridden: `--set detector.type=yolo --set counter.mode=gross`.

## How it works

```
camera ─► rectify (homography → top-down mm) ─► normalise gain
             │                                   │
             │            ┌──────────────────────┴───────────────┐
             ▼            ▼                                      ▼
      belt speed (speed-lane phase correlation       object detection
      + LK flow + object consensus → Kalman)         (classical or YOLO-seg)
             │  odometry D(t)                                    │
             └──────────────► belt-aware tracker ◄───────────────┘
                                   │
                     ┌─────────────┴─────────────┐
                     ▼                           ▼
             line counter                 object speed
      (hysteresis, direction,     (Theil–Sen on ground-contact
       belt-frame duplicate guard)   point, slip vs belt)
```

The ideas that make it robust:

* **Belt odometry first.** An object resting on the belt is stationary *in the belt's frame*.
  The tracker predicts each object as "previous position + measured belt displacement", so
  tracks stay locked through acceleration, braking, stops and reversal, and a lost track coasts
  exactly with the belt. Lost tracks expire after a distance of *belt travel*, not after time,
  so nothing is forgotten during a stop.
* **A textured speed lane** (random-dot tape along the belt edge, kept clear of objects) gives
  the belt speed even on a plain belt that is fully covered with objects. 1-D phase correlation
  with a **phase-slope sub-pixel fit** removes the integer-locking bias of standard peak
  interpolation (belt error went from 2.75% to 0.1%), and gives a *confident* zero when stopped.
* **Off-angle perspective handled properly.** A one-time homography from four ArUco markers
  rectifies the view to millimetres. A subtle effect: the top of an object of height *h* appears
  to move at `v·H/(H−h)` (H = camera height), so object speed is measured at the
  **ground-contact edge** of the silhouette (its extreme point toward the camera), which lies on
  the belt. This took object speed error from about 4% to under 1%.
* **Counting once per physical object.** Crossings need hysteresis and an observed (not
  coasted) position. A duplicate guard compares outlines **in belt coordinates** (fragments and
  ID switches are recognised because a riding object's belt-frame position does not change).
  Net counting makes back-and-forth count once. An exit fallback counts objects missed while
  crossing, but only if they were riding the belt and last seen near the line.
* **Touching objects** (classical detector): cut along internal edges, then merge regions of the
  same *chromaticity* (r,g,b)/(r+g+b). The lit top and shaded side of one box differ in
  brightness, not in chromaticity, while two different objects usually differ. Same-coloured
  touching objects fall back to a distance-transform (h-maxima) watershed.
  The YOLO-seg detector separates instances directly.
* **Camera shake** (`stabilize.py`): corners on the static scene (outside the belt and the
  objects on it) are tracked from a reference frame with pyramidal LK, and each frame is warped
  back onto the calibrated reference with a RANSAC homography. If that fails it chains from the
  last aligned frame. The handheld test clips drift by up to 130 px; the residual is about 0.5 px.
* **Low, oblique cameras** (`detect/image_seg.py`): segmentation runs on the camera image, not
  the rectified one, because rectification smears tall objects. Each mask is clipped to the
  belt-plane region and mapped to belt mm. The part far behind the ground-contact edge (the
  object's top, projected) is cut off, so the footprint stays stable for tracking. Neighbouring
  masks are compared in the image, where tall objects do not overlap.
* **Marker-free calibration** (`tools/calibrate_vp.py`): for an existing camera, the two belt
  edges give the vanishing point of travel. With an assumed focal length and a level camera, that
  gives the across-belt direction, a metric rectangle and the point below the camera. The
  scale comes from the belt width.
* **Lighting:** gain normalisation, brightness-jump detection (that frame's speed measurement
  is skipped), a shadow rule (darker but same chroma = not an object), a belt model frozen while
  the belt is stopped, and phase correlation, which is insensitive to brightness.

## What real footage changed

The first run on real footage counted 6 of 9 parcels and read the belt as stopped while it was
running. Each fix below came from a specific failure in those clips:

| failure on real footage | cause | fix |
|---|---|---|
| belt "stopped" while running | the speed strip included the static belt edge | strip moved onto belt texture; filter resets only on mutually consistent readings |
| odometry jumping back 300 mm | one-frame phase-correlation outliers fed straight into odometry | direct readings bypass the filter only if two frames agree |
| track IDs hopping between touching parcels | gate of 0.6 x box diagonal, and unstable centroids of tall objects | association on the ground-contact point, gate on along-belt error |
| a black-and-white parcel ignored | its average colour equals the grey belt, so it was taken for belt | belt-surface test also needs low texture |
| two touching parcels merged | nesting judged on rectified footprints, which overlap | nesting judged on image masks |
| big suitcases ignored | footprint larger than an area limit tuned for small parcels | limit per site |
| ribbons on bags counted as bags | small coloured masks on top of a bag | minimum footprint area per site |
| slip flags on riding objects | thresholds tuned on noise-free simulation | 35 mm/s or 20% on real footage |

## Setting up a real line

1. **Belt:** a treadmill, or a DIY loop (yoga mat or fabric over two pipes, driven by a drill).
   Tape a **random-dot strip** about 4–5 cm wide along one edge (print one, or splash white
   paint dots on black tape); not regular stripes, which alias. Add a cardboard guide rail so
   objects stay off it.
2. **Markers:** print 4 ArUco markers (DICT_4X4_50, ids 0–3), tape them to the frame *next to*
   the belt, and measure their centres in mm into `config.yaml → aruco.markers`
   (x = along travel, downstream positive; y = across).
3. **Camera:** fixed, high (1.5–2 m), slightly off-angle, 720p/1080p at 25–30 FPS (not 4K).
   **Lock exposure, white balance and focus.** Under mains light use a 1/100 s (50 Hz) or
   1/120 s (60 Hz) shutter.
4. **Geometry:** in `config.yaml → geometry`, set the belt band, speed lane and counting line
   (check them on `out/calibration_preview.png` after calibrating), and the **camera ground
   point** (plumb line from the camera to the belt plane, in the same mm frame).
5. **Calibrate:** `python tools/calibrate.py --source 0`. Check the scale with a ruler on the
   belt (the preview has 100 mm ticks).
   For an existing camera with no markers, use `tools/calibrate_vp.py` (two points on each belt
   edge, belt width, approximate focal length). Write a per-site config that `extends:
   config.yaml` and lists only what differs (see `configs/real_*.yaml`).

### Training the YOLO detector on your own objects

```bash
python tools/extract_frames.py --videos data/videos/a.mp4 data/videos/b.mp4 \
    --out data/dataset --every 10 --autolabel        # draft labels from the classical detector
# review / fix the labels in CVAT, Roboflow or Label Studio (YOLO-seg polygon format)
python tools/train_yolo.py --data data/dataset/data.yaml --epochs 100
python -m conveyor --source 0 --set detector.type=yolo
```

### Ground truth for real footage

`python tools/annotate_gt.py --video data/videos/S5.mp4 --gt data/ground_truth/S5.json`: press
`c` as each object crosses the line, `m` twice to time a belt marker over a known distance,
`s`/`g` at stops and restarts. `tools/evaluate.py` then works on real footage too.

## Repository layout

```
src/conveyor/
  __main__.py        CLI: capture → pipeline → overlay → logs
  pipeline.py        per-frame orchestration
  capture.py         threaded live capture with timestamps; file playback
  calibration.py     homography, ArUco calibration, camera-drift monitor
  preprocess.py      gain normalisation, light-switch detection
  belt_speed.py      phase-slope phase correlation, LK flow, consensus, Kalman, stop logic
  stabilize.py       camera-shake compensation onto the calibrated reference frame
  detect/            classical detector, YOLO-seg on the rectified view, image_seg (camera-image
                     segmentation, e.g. prompt-free YOLOE, mapped onto the belt plane)
  tracker.py         belt-aware two-stage tracker, ground-contact point
  counter.py         line counter, belt-frame duplicate guard, exit fallback
  object_speed.py    Theil–Sen speed, mean speed, slip status
  state_machine.py   RUNNING / ACCELERATING / DECELERATING / STOPPED / REVERSING / DEGRADED
  viz.py             overlay and side panel
  dashboard.py       live web dashboard (--dashboard 8000), standard library only
  logging_io.py      events.jsonl, timeseries.csv, summary.json
tools/
  simulate.py        synthetic off-angle CCTV conveyor + exact ground truth (+ YOLO labels)
  calibrate.py       ArUco / click calibration with rectified preview
  evaluate.py        metrics report vs ground truth
  extract_frames.py  rectified frames for labelling, draft auto-labels
  train_yolo.py      YOLO11n-seg fine-tuning
  annotate_gt.py     manual ground truth for real videos
  benchmark.py       run several videos x detectors and print a comparison table
  calibrate_vp.py    marker-free calibration from the belt edges (vanishing points)
  perturb.py         inject slow-down / stop / dimmed light into real footage, remap ground truth
  distill.py         label site footage with the open-vocabulary teacher, for a fast student
  make_demo.py       assemble the demo video from annotated runs
  run_real.sh        reproduce the real-footage results
tests/               unit tests (pytest)
config.yaml          every tunable parameter
configs/real_*.yaml  per-site settings for the real clips (extends config.yaml)
data/real/           calibrations, stabiliser reference frames, hand-made ground truth
```

## Outputs

`out/<run>/events.jsonl` has one line per count, duplicate, reversal or state change, with the
object's speed, slip and status. `timeseries.csv` has per-frame belt speed, confidence, state,
count and processing time. `summary.json` has totals, time in each state and the list of stops.

## Known limitations

* **Classical detector:** objects nearly the colour of the belt, and near-black objects on a
  dark belt, are missed (indistinguishable from belt or shadow by colour). Two touching objects
  of the *same colour* with no visible seam merge into one. Use the YOLO detector for these.
* **Small real test set.** Two public clips (30 crossings) plus one edited clip. They are
  enough to find real failure modes but not to quote an accuracy for a new site: annotate
  10-20 minutes of the target camera (`tools/annotate_gt.py`) and run `tools/evaluate.py`.
* **Assumed scale on the public clips** (belt width, suitcase size): absolute mm/s there may
  be off by 10-20%. On a real install, measure the markers or the belt width.
* **Speed lane required** for best belt-speed accuracy on a plain belt. Without it, belt speed
  falls back to open-belt optical flow (needs texture) and then to the consensus of riding objects.
* **Camera ground point** must be measured for accurate speeds of tall objects from an off-angle
  camera. If it is left `null`, tall objects read a few percent fast.
* **YOLO on CPU-only hardware** is slower than real time at 30 FPS; use ONNX export
  (`train_yolo.py --export-onnx`), a lower `imgsz`, or the classical detector.
* Objects fully stacked on top of each other, or hidden behind a taller object for their whole
  crossing, cannot be counted from a single camera.
