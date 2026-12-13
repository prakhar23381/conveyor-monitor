# Conveyor Belt Vision Monitor: Plan of Action

> **Goal:** From a single fixed camera watching a moving surface, report three live numbers:
> 1. **Object count**: how many objects have passed.
> 2. **Object speed**: the speed of each object.
> 3. **Belt speed**: the speed of the surface itself.
>
> The system must keep working when the line misbehaves: objects touching, uneven spacing, the belt slowing or stopping, and lighting changing.

---

## Table of Contents

1. [Success Criteria](#1-success-criteria)
2. [What Makes This Hard](#2-what-makes-this-hard)
3. [Core Design Idea: Belt Odometry](#3-core-design-idea-belt-odometry)
4. [Physical Set-up](#4-physical-set-up)
5. [System Architecture](#5-system-architecture)
6. [Module Design](#6-module-design)
   - 6.1 Capture
   - 6.2 Calibration (pixels to millimetres)
   - 6.3 Belt Speed Estimator
   - 6.4 Object Detection and Segmentation
   - 6.5 Tracking
   - 6.6 Counting
   - 6.7 Object Speed
   - 6.8 Line State Machine
   - 6.9 Lighting Robustness
   - 6.10 Output, Dashboard and Logging
7. [Edge-Case Handling Matrix](#7-edge-case-handling-matrix)
8. [Configuration](#8-configuration)
9. [Repository Structure](#9-repository-structure)
10. [Tech Stack](#10-tech-stack)
11. [Testing and Evaluation](#11-testing-and-evaluation)
12. [Performance Budget](#12-performance-budget)
13. [Milestones and Timeline](#13-milestones-and-timeline)
14. [Risks and Mitigations](#14-risks-and-mitigations)
15. [Deliverables and Demo Video Script](#15-deliverables-and-demo-video-script)
16. [Future Extensions](#16-future-extensions)
17. [What Was Built and What Testing Changed](#17-what-was-built-and-what-testing-changed)

---

## 1. Success Criteria

| # | Metric | Target | How it is measured |
|---|--------|--------|--------------------|
| 1 | Count accuracy | ≥ 98% over the full test set; 0 double counts in the "touching objects" scenario | Hand-counted ground truth per test video |
| 2 | Object speed error | MAE ≤ 5% of true speed (or ≤ 10 mm/s at low speeds) | Hand-annotated object positions on sampled frames |
| 3 | Belt speed error | MAE ≤ 3% while running; reports **0** within 0.5 s of a stop | Marker on belt timed over a known distance, plus motor/treadmill setting |
| 4 | Stop detection latency | ≤ 0.5 s from physical stop to "STOPPED" | Frame-level annotation |
| 5 | Real-time throughput | ≥ 25 FPS end-to-end at 720p on a laptop CPU (≥ 30 FPS with GPU/Apple MPS) | Built-in profiler |
| 6 | End-to-end latency | ≤ 150 ms from frame capture to number on screen | Timestamp difference |
| 7 | Lighting robustness | Count accuracy drops by no more than 2 points under the lighting-change scenarios | Same scenarios with lights dimmed or switched, or a torch shone across the belt |

"Real-time" here means the system processes the live feed at camera rate and never builds a growing backlog. If it falls behind, it drops frames on purpose and uses true timestamps, so speeds stay correct.

---

## 2. What Makes This Hard

A naive pipeline (background subtraction → blobs → line crossing → pixel distance per frame) breaks in several known ways. The design is built around each of these:

| Problem | Why the naive approach fails |
|---|---|
| **Moving background** | The belt itself moves. If it has any texture (seams, dirt, weave), frame differencing and MOG2 light up the whole belt as "foreground". |
| **Belt stops** | Background models absorb objects that sit still. After a stop they "disappear", and they reappear as new objects when the belt restarts, which causes double counts. |
| **Touching or overlapping objects** | Two touching objects merge into one blob, so the system undercounts. A blob that later splits gives two tracks with one ID history, so the system may overcount. |
| **Uneven spacing / bursts** | Fixed gating windows and fixed "one object per N frames" assumptions fail. |
| **Speed changes** | Constant-velocity trackers lose objects when the belt accelerates or brakes. |
| **Lighting changes** | Clouds, switched lights, shadows from people walking by, and 50 Hz flicker all break fixed thresholds and background models. |
| **Perspective** | One pixel near the camera covers fewer millimetres than one far away, so speeds in px/s are not comparable across the frame. |
| **Frame-rate jitter** | Webcams and IP streams do not deliver a constant FPS. "Pixels per frame × nominal FPS" gives wrong speeds. |
| **Textureless belt** | Optical flow and phase correlation need texture. A plain black rubber belt has almost none. |
| **Object ≠ belt speed** | Objects can slip, roll, get stuck on a guide rail, or be pushed by hand. Object speed must be measured, not assumed to equal belt speed. |

---

## 3. Core Design Idea: Belt Odometry

The key observation is that **an object resting on the belt is almost stationary in the belt's own frame of reference.**

So the system first measures the belt's motion (its *odometry*: cumulative distance travelled, `D(t)` in mm). Then, for every object, it keeps two coordinates:

- **World position** `x_w(t)`: where the object is along the belt axis in the camera's rectified view (mm).
- **Belt-frame position** `x_b(t) = x_w(t) − D(t)`: where the object sits *on the belt*.

What this gives us:

1. **Tracking becomes almost trivial.** The predicted next position of every object is "previous position + belt displacement since the last frame". This holds whether the belt runs fast, slows down, stops or reverses. Data association stays reliable through speed changes that would break a constant-velocity model.
2. **Stops are not special.** When `D(t)` stops increasing, the predictions stop moving too. Nothing is absorbed into a background model.
3. **Slip detection comes for free.** If `x_b` of an object drifts, the object moves relative to the belt (rolling, stuck, or pushed). We report it, and we show the object's own speed as distinct from the belt speed.
4. **Duplicate protection.** Before counting, a new track whose belt-frame position matches a recently counted object is recognised as the same physical object (for example after an ID switch or a short occlusion).

The rest of the plan follows from this: **measure the belt robustly first, then track objects relative to it.**

---

## 4. Physical Set-up

### 4.1 Moving surface (pick one; listed in order of preference)

| Option | Pros | Cons |
|---|---|---|
| **A. Home treadmill** | Real belt, adjustable and *known* speed (gives ground truth), can stop or slow | Needs access to one; dark textureless belt (fixed with tape markers) |
| **B. DIY loop belt**: a yoga mat or fabric strip looped over two PVC pipes or rolling pins, driven by a cordless drill or by hand crank | Fully controllable: vary speed, stop, jerk, reverse | Takes about 2 h to build; speed less constant |
| **C. Paper or kraft roll pulled across a table** (by hand or motor onto a take-up roll) | Cheapest and quickest; printed texture | Not a loop; limited run length per take |

The default choice is **A if available, otherwise B.** Whichever surface is used, two changes are made:

- **Speed lane:** a strip of high-contrast markers along one edge of the belt (alternating black and white tape, or a printed random-dot pattern about 3 cm wide). Objects are kept off this lane by a cardboard guide rail. The belt-speed estimator always has clean texture there, even if the main belt is plain and covered with objects.
- **Ground-truth marker:** one distinctive coloured tape mark on the belt, used to time the belt over a measured distance with a stopwatch, or frame-by-frame from the video.

### 4.2 Objects

Use a deliberately varied set (about 15–25 items) to stress the system:

- Different sizes: matchbox to shoebox.
- Different shapes: boxes, cylinders (cans, which can roll), irregular items (fruit, toys).
- Different colours, including **one object close to the belt colour** (hard case) and **one reflective or shiny object** (specular highlights).
- Some identical copies (to show that counting does not depend on appearance).

### 4.3 Camera

- **Device:** USB webcam (Logitech C920-class) or a phone used as a webcam (Continuity Camera, DroidCam or an IP Webcam app streaming RTSP/HTTP).
- **Mounting (CCTV-style, as the submission requires):** high and **slightly off-angle**, the way a real ceiling or wall CCTV camera sees a line. That means about 1.5–2 m up, looking down at roughly 30–45° from vertical, offset to one side of the belt and angled along it. A tripod at full height, a shelf, or a wardrobe top all work. Do **not** film straight down: the brief explicitly asks for an off-angle view, and handling perspective correctly is part of what is being tested. Calibration (6.2) rectifies the view to a top-down metric frame, so the rest of the pipeline is unaffected.
- **Keep the angle moderate:** too steep an angle causes tall objects to hide objects behind them (more occlusion) and compresses far-away belt pixels (lower resolution there). Check that the far end of the visible belt still has at least about 1 px per 2 mm after rectification.
- **Field of view:** about 60–100 cm of belt length, with the entry and exit visible, so each object is seen for at least about 1 s at maximum belt speed. That gives enough samples for a stable speed estimate.
- **Settings (critical):**
  - **Lock exposure, white balance and focus** (`v4l2-ctl`, the OBS virtual camera, or the phone app's manual mode). Auto-exposure "breathing" looks like a lighting change to the algorithms.
  - **Shutter ≤ 1/250 s** to limit motion blur at speed. Under mains lighting, use a multiple of the flicker period (1/100 s or 1/50 s at 50 Hz; 1/120 or 1/60 at 60 Hz). If flicker banding appears, choose the flicker-safe shutter and accept some blur.
  - **Resolution / FPS:** 1280×720 at 25–30 FPS (CCTV-like; **not 4K**, as the brief requires). 60 FPS only if the belt is very fast. A phone set to 4K must be switched to 720p or 1080p.
  - **CCTV realism:** a fixed camera that is never moved during a take, no zooming, no handheld footage. Some compression and noise are fine and are part of the test.
- **Lighting:** one stable main light plus deliberate "disturbance" sources for testing (a room light switch, a desk lamp, a torch for moving shadows, a curtain for daylight changes).

### 4.4 Scale reference

- Print **4 ArUco markers** (DICT_4X4_50) and tape them at the corners of the region of interest, on the frame next to the belt, *not on the belt itself*. Measure the distances between their centres with a tape measure.
- Or use a ruler or checkerboard of known size placed on the belt for a one-time calibration.

---

## 5. System Architecture

```
                         ┌──────────────────────────────────────────────┐
   Camera / RTSP / file  │                 CAPTURE THREAD                │
   ─────────────────────►│  grab frame + monotonic timestamp → ring buf  │
                         └──────────────────────┬───────────────────────┘
                                                │ latest frame (drop stale)
                                                ▼
                         ┌──────────────────────────────────────────────┐
                         │            PREPROCESS                         │
                         │  undistort → homography warp to belt-plane    │
                         │  (mm grid) → illumination normalisation       │
                         └───────┬───────────────────────────┬──────────┘
                                 │                           │
                 speed-lane strip│                           │ belt ROI
                                 ▼                           ▼
      ┌──────────────────────────────────┐   ┌───────────────────────────────────┐
      │     BELT SPEED ESTIMATOR          │   │   OBJECT DETECTOR / SEGMENTER      │
      │  phase correlation (+LK flow)     │   │  YOLO-seg (primary) or             │
      │  masked by object boxes           │   │  belt-appearance model + watershed │
      │  → Δd, confidence                 │   │  (fallback / baseline)             │
      │  → Kalman (pos, vel, acc)         │   │  → boxes, masks, scores            │
      │  → D(t) odometry, v_belt(t)       │   └─────────────────┬─────────────────┘
      └──────────┬───────────────────────┘                     │
                 │ Δd for prediction                           │
                 ▼                                             ▼
      ┌─────────────────────────────────────────────────────────────────────┐
      │                       TRACKER (belt-aware)                           │
      │  predict: x̂ = x + Δd_belt (+ per-track slip term)                   │
      │  associate: Hungarian on IoU + belt-frame distance (ByteTrack-style  │
      │  two-stage high/low score)                                           │
      │  manage: tentative → confirmed → lost → deleted                       │
      └──────────┬────────────────────────────────┬─────────────────────────┘
                 │ tracks                         │ tracks
                 ▼                                ▼
      ┌─────────────────────────┐      ┌───────────────────────────────────┐
      │   COUNTER                │      │   OBJECT SPEED ESTIMATOR           │
      │  virtual line + hyster.  │      │  robust regression over a window   │
      │  once per physical obj.  │      │  of mm positions vs. timestamps    │
      │  direction-aware         │      │  → v_obj, slip = v_obj − v_belt    │
      └──────────┬──────────────┘      └──────────────────┬────────────────┘
                 └───────────────┬────────────────────────┘
                                 ▼
      ┌─────────────────────────────────────────────────────────────────────┐
      │   LINE STATE MACHINE  (RUNNING / ACCEL / DECEL / STOPPED / REVERSE /  │
      │                        DEGRADED)                                      │
      └──────────┬──────────────────────────────────────────────────────────┘
                 ▼
      ┌─────────────────────────────────────────────────────────────────────┐
      │  OUTPUT: overlay video · live HUD · web dashboard (WebSocket) ·      │
      │          CSV/JSONL event log · Prometheus-style metrics              │
      └─────────────────────────────────────────────────────────────────────┘
```

**Threading model:** one capture thread (never blocks, always keeps the newest frame), one processing thread (the pipeline above), one output thread (video writer and dashboard push). Queues are bounded at size 1–2 so latency cannot build up. Every frame carries its **capture timestamp**, and all speeds use real `Δt`, never `1/FPS`.

---

## 6. Module Design

### 6.1 Capture

- Source abstraction: `cv2.VideoCapture` for webcam index, RTSP/HTTP URL or file. A file source supports `--realtime` (pace playback by timestamps) and `--fast` (process as fast as possible, for evaluation).
- Timestamps: use `time.monotonic()` at grab. For files, use `CAP_PROP_POS_MSEC`. Log measured FPS and jitter.
- **Frame-drop policy:** if processing is slower than capture, drop the oldest frames. The belt estimator then sees larger displacements between processed frames, so its search range is set from `v_max × Δt_max`.
- Record raw input to disk (optional `--record`) so every live run can be replayed exactly for debugging and evaluation.

### 6.2 Calibration (pixels to millimetres)

A one-time step, saved to `calibration.yaml`.

1. **Lens undistortion (optional):** checkerboard calibration with `cv2.calibrateCamera` if the lens is wide-angle. Phone and webcam lenses at 720p are often good enough without it. Measure the error and decide.
2. **Belt-plane homography:** detect the 4 ArUco markers (or click 4 points), and map them to their known real-world coordinates in mm. `cv2.findHomography` gives `H`.
3. **Rectified belt view:** `cv2.warpPerspective(frame, H_scaled, (W, L))` produces a top-down image where **1 px = k mm** (e.g. k = 1 or 2), with the **belt-travel axis aligned to the image x-axis**. Everything downstream works in this space, so speeds are in mm/s directly and perspective is gone.
4. **Belt direction:** the user clicks two points along the direction of travel, or it is inferred automatically from the dominant flow over the first few seconds of running. The sign convention (positive = downstream) is stored.
5. **Regions:** in rectified coordinates, define:
   - `belt_roi`: the area where objects travel.
   - `speed_lane`: the marker strip used for belt speed.
   - `count_line`: the x-position of the virtual counting line, with a hysteresis band `±h` mm.
   - `entry_zone` / `exit_zone`: used for track birth and death logic.
6. **Validation:** place a ruler on the belt and check that the measured length is within ±1%. Print the residual error.
7. **Auto re-check:** the ArUco markers stay in view during operation. If their detected positions drift by more than a few pixels (camera bumped), raise a `CALIBRATION_DRIFT` warning and optionally recompute `H` live.

**Height note (important with an off-angle camera):** the homography is exact only for points *on the belt plane*. A point at height *h* projects onto the belt plane at `N + (p − N)·H/(H − h)`, where N is the point below the camera and H the camera height. So the top of a tall box is displaced away from the camera, and the displacement **grows with distance from N**. As a result, the top appears to move **faster** than the object, by a factor `H/(H − h)` (about 6% for a 100 mm box with the camera at 1.8 m). The offset is not constant, so it does not cancel in the speed. *(The first draft of this plan claimed it did; the simulator showed a consistent 2–5% speed overestimate, which is how this was found.)* Mitigations:
- Measure object speed at the **ground-contact edge**: the extreme point of the silhouette along a fixed direction toward the camera's ground point N. That part of the outline is the object's footprint, which is on the belt, and because the direction is fixed it is the same physical point in every frame. N is measured once with a plumb line and stored in the config.
- Keep the mask centroid for association and counting (it is more stable); the counting moment shifts slightly but consistently.
- Measure the residual error on tall and flat objects in evaluation (S10).

### 6.3 Belt Speed Estimator

This is the most important module, because tracking, counting and stop detection all depend on it.

**Primary method: masked phase correlation on the speed lane.**

1. Crop the rectified `speed_lane` strip at frames `t−1` and `t`. Convert to grayscale and apply a Hanning window.
2. Use `cv2.phaseCorrelate(prev, curr)`, which returns sub-pixel shift `(dx, dy)` and a **peak response** (0–1) that serves as a confidence measure.
3. Because the strip has strong, high-contrast texture and objects are kept off it, this works on any belt.
4. Phase correlation works on **normalised** spectra, so it is largely **insensitive to global brightness changes**. That is the main reason for choosing it over raw template matching.

**Secondary method: masked sparse optical flow on the open belt.**

- Shi–Tomasi corners in `belt_roi`, **excluding object masks dilated by a margin**. Pyramidal Lucas–Kanade to the next frame, with a forward–backward consistency check.
- The belt displacement is the **median** of the flow along the belt axis (robust to outliers), with inlier ratio as confidence.
- This provides redundancy if the speed lane is damaged or occluded, and gives a cross-check.

**Third fallback: object consensus.**

- If both methods have low confidence (e.g. the belt is fully covered or the lane is occluded by a hand), use the median displacement of confirmed object tracks with low historical slip. Objects ride the belt, so their consensus is a good proxy.

**Fusion and filtering:**

- Each method yields a measurement `z = Δd / Δt` with a variance derived from its confidence. They are fused in a **Kalman filter** with state `[d, v, a]` (position, velocity, acceleration; a constant-acceleration model that copes with ramps up and down).
- Process noise is tuned so the filter follows real accelerations within about 0.2 s while smoothing jitter.
- **Outlier gating:** measurements whose Mahalanobis distance exceeds a threshold are rejected (e.g. a hand swiped over the lane).
- **Outputs:**
  - `v_belt(t)` in mm/s, also shown in m/min (the unit industry uses).
  - `D(t)`: cumulative belt odometry in mm.
  - `Δd` per frame, sent to the tracker.
  - `confidence ∈ [0, 1]`.

**Stop detection:**

- Phase correlation of a static textured strip gives a shift of exactly about 0 with a high peak, so a stop is a **confident zero**, unlike optical flow, which yields noise.
- `STOPPED` when `|v_belt| < v_stop` (e.g. 5 mm/s) for ≥ 0.3 s. Hysteresis to resume: `|v_belt| > 2·v_stop` for ≥ 0.2 s.
- While stopped, the displayed speed is clamped to `0.0` (no jitter like "0.3 mm/s").

**Displacement range:** phase correlation handles shifts up to about half the window. Window width is chosen so that `v_max · Δt_max < 0.4 · window_width`. At high speeds, a coarse-to-fine search on a downscaled image avoids wrap-around ambiguity.

### 6.4 Object Detection and Segmentation

Two detectors are built behind one interface (`detect(frame_rectified) → [Detection(box, mask, score)]`). A bake-off on recorded test videos decides which one is the default.

#### 6.4.a Classical baseline: belt-appearance model

Used for the first working version, and as a fallback with no GPU and no training data.

- **Belt model:** do *not* use a background model of pixels (the belt moves). Model the belt's **appearance statistics** instead:
  - A plain belt: a per-row colour model (mean and covariance in Lab space), learned from object-free frames and updated slowly using only pixels outside object masks.
  - A textured belt: compare against a **motion-compensated reference**. Warp the previous frame forward by `Δd_belt` and take the absolute difference. Belt texture cancels out; objects moving with the belt *also* cancel out, so this is used only for change detection at the entry zone. It is combined with the colour model.
- **Foreground mask:** Mahalanobis distance to the belt colour model above a threshold, followed by morphological open and close, and filling of holes.
- **Splitting touching objects:**
  1. Distance transform of the mask.
  2. Peaks of the distance transform (with a minimum size constraint) as markers.
  3. Watershed on the gradient image, seeded by the markers.
  4. Reject segments smaller than `min_area`. Merge over-segmented slivers using solidity and convexity checks.
- **Shadows:** in Lab space, shadows mostly reduce L while keeping a and b, so pixels with low L but belt-like chroma are classified as shadow, not object.

#### 6.4.b Learned detector (primary, for robustness)

- **Model:** Ultralytics **YOLO11n-seg** (or YOLOv8n-seg), pretrained on COCO. The nano model is used for real-time CPU inference at 640 px.
- **Single class `object`** (class-agnostic). The manager wants a count of items, not a classification, and one class generalises to unseen items.
- **Dataset:**
  - Record about 10 minutes across all test conditions (speeds, spacing, touching, lights).
  - Extract about 400–800 frames: sample uniformly, then add frames from the hardest moments (touching, partial entry or exit, dim light).
  - Label with **SAM 2 / auto-annotation** (click a point per object, review the masks) in Roboflow or CVAT. Expected effort: about 1–2 hours.
  - Splits: 70/15/15, **split by recording session**, not by frame, to avoid leaking near-duplicate frames.
- **Augmentation:** brightness, contrast and gamma (±40%), HSV jitter, motion blur, Gaussian noise, random shadows (synthetic dark polygons), mosaic, horizontal flip (along the belt axis).
- **Training:** about 100 epochs at 640 px. This takes minutes on a GPU, or Colab or Apple MPS.
- **Inference details:**
  - Run on the **rectified** belt ROI so the object scale is consistent.
  - Use a low confidence threshold (0.25) and send both high- and low-score detections to the tracker (ByteTrack two-stage association). This recovers objects during dim or blurred frames.
  - Use NMS with class-agnostic IoU 0.5. Touching objects are separated by the instance masks themselves.
- **Hard negatives:** include frames with hands, shadows and empty belts, so these are not detected as objects.

#### 6.4.c Choosing the default

Run both detectors on the evaluation set (Section 11). Choose based on count accuracy on the touching and lighting scenarios first, and FPS second. Expected outcome: YOLO-seg is the default, with the classical pipeline kept as `--detector classical` for low-power hardware and as a sanity cross-check.

### 6.5 Tracking

A custom, belt-aware tracker in the style of **ByteTrack**, with the motion model replaced by belt odometry.

**Track state** (in rectified mm coordinates): `x, y, w, h`, belt-frame position `x_b`, per-track slip velocity `s` (relative to the belt), position history `[(t, x, y)]`, score history, age, hits, misses, `counted` flag and direction.

**Per frame:**

1. **Predict:** `x̂ = x + Δd_belt + s·Δt`, `ŷ = y` (objects do not move across the belt unless they slip. Lateral motion is modelled with small noise).
2. **Associate (two stages):**
   - Stage 1: high-score detections vs. all active tracks. Cost = `1 − IoU(predicted box, detection)`, combined with normalised centre distance in belt coordinates (the distance term helps small, fast or blurred objects whose IoU is 0). Solve with the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) and gate on maximum cost.
   - Stage 2: low-score detections vs. tracks still unmatched (recovers dim or blurred objects).
   - Optional stage 3 (cheap appearance check): for ambiguous matches (two candidates with close costs), compare colour histograms of the masks.
3. **Update:** matched tracks update position. The slip term `s` is updated with a slow exponential moving average of `(observed − belt-predicted)` displacement. A track that keeps a large `s` is flagged as slipping.
4. **Lifecycle:**
   - New detection, unmatched → **tentative**. It becomes **confirmed** after `n_init = 3` hits within 5 frames. This suppresses one-frame false positives (glare, hands).
   - Unmatched confirmed track → **lost**. It is kept and predicted forward using **belt odometry** for up to `max_lost` (e.g. 1.0 s **of belt travel**, not of wall time: while the belt is stopped, a lost track does not expire just because time passes).
   - Lost track predicted beyond the exit zone, or exceeding `max_lost` → **deleted**.
   - Births are expected in the entry zone. A birth mid-belt is allowed (an object placed by hand) but is logged as `MIDBELT_BIRTH`.
5. **Merge and split handling:**
   - **Merge** (two tracks → one detection, possible with the classical detector): both tracks are kept. The detection updates the better-matching track; the other coasts on belt odometry. When the blob splits again, the coasting track re-associates. Because both objects move with the belt, the odometry prediction stays accurate during the merge.
   - **Split** (one track → two detections): the extra detection starts a tentative track. The counter's belt-frame duplicate check (6.6) prevents the split from causing a double count if it happens near the counting line.

### 6.6 Counting

- **Virtual counting line** at `x = x_line` (rectified mm), placed in the centre to late part of the field of view, where tracks are mature and well confirmed. It sits away from the edges, where objects are partly visible.
- **Crossing rule with hysteresis:** a track is counted when its position moves from `x < x_line − h` to `x > x_line + h` in the downstream direction (e.g. `h = 15 mm`). The centre point of the object is used, so objects that are partly visible near the edges do not cause false crossings.
- **Once per physical object:**
  - Each track has a `counted` flag. It is counted at most once.
  - **Belt-frame duplicate guard:** when counting, check the list of recently counted objects (last N, held in belt-frame coordinates `x_b`). If a new crossing has `|x_b − x_b_prev| < τ` (e.g. half the object length) and `|y − y_prev| < τ_y`, it is the same physical object after an ID switch, so it is **not** counted again. This works because a counted object's belt-frame position does not change while it rides the belt.
- **Direction-aware:** an upstream crossing (belt reversing, or an object pulled back by hand) **decrements a "reversed" counter** and is logged. It does not decrement the main count unless configured (`count_mode: net | gross`). Default: **net count**, so that an object going back and forth is counted once in total.
- **Fallback count:** if a confirmed track is deleted in the exit zone without having crossed the line (missed detections around the line), it is still counted, as long as it was seen upstream of the line and is now beyond it. This guards against misses caused by line-local occlusion.
- **Derived numbers:** throughput (objects per minute, rolling 60 s), gaps between objects (in mm of belt and in seconds), and counts per belt state.

### 6.7 Object Speed

For each confirmed track:

- **Instantaneous speed:** a robust linear fit (Theil–Sen, or least squares with outlier rejection) of `x(t)` over a sliding window of the last `W` observations (e.g. 0.5 s). The slope is the speed in mm/s. Real timestamps are used, so jitter and dropped frames do not bias the result.
- **Reported speed per object:**
  - Live: the current window speed, shown next to the object's box.
  - Final, when the object crosses the counting line: the **mean speed over its whole visible trajectory** (most stable), stored in the event log along with min, max and standard deviation.
- **Sub-pixel accuracy:** speeds come from mask centroids (more stable than box centres), in rectified mm.
- **Relative speed:** `slip = v_obj − v_belt`. Displayed when `|slip| > max(20 mm/s, 10%)`, with a status per object: `riding`, `slipping`, `stuck`, `rolling` or `pushed`.
- **Uncertainty:** the standard error of the slope is reported. With a short track (object only visible briefly), the speed is shown with lower confidence (e.g. greyed out).

### 6.8 Line State Machine

```
              v>v_run (0.2s)                 |a| small
   STOPPED ─────────────────► ACCELERATING ─────────────► RUNNING
      ▲                                                     │
      │ |v|<v_stop (0.3s)                       a<-a_th     │
      └──────────────────────  DECELERATING ◄───────────────┘
   any state ──(v<−v_run)──► REVERSING
   any state ──(belt confidence low > 1s)──► DEGRADED (show last good value + warning)
```

- States are shown on the HUD and logged with timestamps (useful for the plant manager: uptime percentage, number of stops and their durations).
- In `DEGRADED`, the system says so honestly instead of displaying a confident but wrong number.

### 6.9 Lighting Robustness

Applied in layers:

1. **Camera:** locked exposure and white balance, flicker-safe shutter (4.3).
2. **Preprocessing:** CLAHE on the L channel of the rectified image (a tile grid over the belt ROI) evens out local brightness and shadows. Global gain normalisation: scale each frame so the speed lane's median brightness matches a reference.
3. **Belt speed:** phase correlation on normalised spectra is invariant to global gain. A **sudden global brightness change** (light switch) is detected through the frame-mean jump, and the belt-model update and that frame's flow measurement are skipped for 1–2 frames, so the brightness jump does not produce a fake displacement spike.
4. **Detection:**
   - YOLO: trained with heavy photometric augmentation and with frames from all lighting conditions.
   - Classical: chroma-based belt model (Lab a and b) with a shadow rule; an adaptive model that updates only on pixels outside objects.
5. **Tracking:** low-score association (ByteTrack stage 2) keeps tracks alive through dark or blurred frames. Lost tracks coast on belt odometry.
6. **Monitoring:** frame brightness, contrast and blur (variance of the Laplacian) are logged. If the image is too dark or blurred to trust, the state becomes `DEGRADED`.

### 6.10 Output, Dashboard and Logging

- **Overlay video** (also saved to MP4 for the submission):
  - Bounding boxes or masks coloured by track ID, with ID, live speed and slip flag.
  - Counting line, hysteresis band, entry and exit zones.
  - Speed lane highlighted, with live phase-correlation confidence.
  - A HUD panel with **COUNT**, **BELT SPEED (mm/s and m/min)**, **BELT STATE**, throughput per minute, FPS, latency.
  - A mini plot: belt speed over the last 30 s (sparkline) with each counted object marked as a tick.
  - An optional side-by-side inset of the rectified top-down view.
- **Web dashboard (stretch):** a FastAPI server with a WebSocket that pushes `{count, belt_speed, state, recent_objects[]}` at 5–10 Hz. A single-page HTML/JS front end shows three large numbers, a live speed chart and a table of recent objects. This represents what a plant manager would actually look at, away from the camera.
- **Event log (JSONL):** one line per event:
  ```json
  {"t": 12.481, "event": "count", "id": 37, "count": 21, "speed_mm_s": 182.4, "speed_std": 3.1, "belt_mm_s": 184.0, "slip": -1.6, "status": "riding"}
  {"t": 15.002, "event": "state", "from": "RUNNING", "to": "DECELERATING"}
  ```
- **Time-series CSV:** per-frame `t, belt_speed, belt_conf, odometry, n_tracks, fps, latency`, used for plots and evaluation.
- **Run summary** at exit: totals, mean and percentile speeds, time spent in each state, number of stops.

---

## 7. Edge-Case Handling Matrix

| Situation | What happens | Mechanism |
|---|---|---|
| Two objects touching side by side | Counted as 2 | Instance segmentation (YOLO-seg) or distance-transform watershed; separate tracks |
| Objects touching end to end (nose to tail) | Counted as 2 | Same as above; belt-frame positions differ by about one object length |
| One object partly on top of another | Usually 2; may miss the fully hidden one | Documented limitation; detector trained on stacked examples |
| Uneven spacing, bursts, long gaps | No effect | No assumptions about spacing or frequency; tracking is per object |
| Belt slows | Belt speed follows within about 0.2 s; tracks stay locked | Constant-acceleration Kalman; tracker predicts from odometry |
| Belt stops | Belt speed shows 0.0, state STOPPED; objects keep their IDs; count does not change | Phase correlation gives a confident zero; no background absorption; `max_lost` measured in belt travel |
| Belt restarts | Same IDs resume; no recount | Belt-frame positions unchanged during the stop |
| Belt reverses | State REVERSING; upstream crossings logged; net count is correct | Signed velocity; direction-aware counter |
| Object slips, rolls or is stuck | Its own speed is reported; flagged as slipping | Per-track speed fit; slip term in the tracker |
| Object placed mid-belt by hand | Counted when it crosses the line; logged as a mid-belt birth | Births allowed anywhere; counting is line-based |
| Object removed mid-belt by hand | Not counted (never crossed); logged as a mid-belt loss | Exit-zone fallback only applies beyond the line |
| Hand reaches over the belt | Not counted | Hard negatives in training; `n_init` confirmation; hand does not ride the belt (slip check) |
| Lights switched on or off | Brief dip in confidence; counts unaffected | Gain normalisation, frame skip on brightness jump, ByteTrack low-score association |
| Moving shadow (person walking past) | Not detected as an object | Chroma-based shadow rule; trained with synthetic shadows |
| 50/60 Hz flicker | No banding or brightness jitter | Flicker-safe shutter, gain normalisation |
| Object the same colour as the belt | Detected by YOLO via shape and edges; classical detector may miss it | Documented; one of the hard test cases |
| Plain, textureless belt | Belt speed still measured | Speed lane with marker pattern; object-consensus fallback |
| Belt fully covered by objects | Belt speed still measured | Speed lane kept clear by a guide rail; object consensus |
| Camera bumped | Warning raised; optional live re-calibration | ArUco drift check |
| Processing slower than camera | Older frames dropped; speeds stay correct | Real timestamps; bounded queues; search range scaled to Δt |
| Object partly in view at the edges | Not counted until its centre crosses the line | Line in mid-field; hysteresis band |
| ID switch near the line | No double count | Belt-frame duplicate guard |

---

## 8. Configuration

All tunable values live in one `config.yaml` (CLI flags override them). Example:

```yaml
source: 0                    # webcam index, RTSP URL, or video file
resolution: [1280, 720]
fps: 30
calibration_file: calibration.yaml
rectified_mm_per_px: 2.0

belt_speed:
  method: [phase_corr_lane, lk_flow, object_consensus]
  stop_threshold_mm_s: 5
  stop_hold_s: 0.3
  resume_hold_s: 0.2
  kalman: {process_acc_std: 300, meas_std_base: 5}

detector:
  type: yolo                 # yolo | classical
  weights: models/belt_obj_seg.pt
  imgsz: 640
  conf_low: 0.10
  conf_high: 0.40
  min_area_mm2: 400

tracker:
  n_init: 3
  max_lost_belt_mm: 250
  iou_weight: 0.6
  dist_weight: 0.4
  max_cost: 0.8

counter:
  line_x_mm: 450
  hysteresis_mm: 15
  mode: net                  # net | gross
  dup_guard_mm: 40

object_speed:
  window_s: 0.5
  slip_flag_mm_s: 20
  slip_flag_ratio: 0.10

output:
  show_window: true
  save_video: out/run.mp4
  event_log: out/events.jsonl
  timeseries: out/timeseries.csv
  dashboard: {enabled: false, port: 8000}
```

---

## 9. Repository Structure

```
conveyor-monitor/
├── README.md                  # quick start, demo GIF, results table
├── PLAN.md                    # this document
├── config.yaml
├── requirements.txt / pyproject.toml
├── calibration.yaml           # generated
├── models/
│   └── belt_obj_seg.pt        # trained weights (or download script)
├── src/conveyor/
│   ├── __main__.py            # CLI entry: python -m conveyor --source 0
│   ├── capture.py             # threaded capture, timestamps, recording
│   ├── calibration.py         # ArUco/click homography, undistort, ROI tool
│   ├── preprocess.py          # rectify, CLAHE, gain normalisation
│   ├── belt_speed.py          # phase corr, LK flow, consensus, Kalman, stop logic
│   ├── detect/
│   │   ├── base.py            # Detection dataclass, Detector protocol
│   │   ├── yolo.py            # YOLO-seg wrapper
│   │   └── classical.py       # belt-appearance model + watershed
│   ├── tracker.py             # belt-aware ByteTrack-style tracker
│   ├── counter.py             # line crossing, hysteresis, dup guard
│   ├── object_speed.py        # robust windowed regression, slip
│   ├── state_machine.py       # RUNNING/STOPPED/... logic
│   ├── viz.py                 # overlays, HUD, sparkline
│   ├── dashboard/             # FastAPI + WebSocket + static HTML (stretch)
│   ├── logging_io.py          # JSONL events, CSV time-series
│   └── profiler.py            # per-stage timing
├── tools/
│   ├── calibrate.py           # interactive calibration
│   ├── extract_frames.py      # dataset frame sampling
│   ├── train_yolo.py          # fine-tuning script
│   ├── annotate_gt.py         # click tool for ground-truth positions/counts
│   └── evaluate.py            # compares a run's logs with ground truth → report
├── data/
│   ├── videos/                # recorded test scenarios (git-ignored / LFS)
│   └── ground_truth/          # counts, belt timings, object positions
└── tests/
    ├── test_belt_speed.py     # synthetic shifted textures → known shift
    ├── test_counter.py        # synthetic tracks: crossings, reversals, ID switch
    ├── test_tracker.py        # synthetic detections with stops/merges
    └── test_object_speed.py   # noisy trajectories → known slope
```

### 9.1 Compact layout for the upload form

The form's code upload accepts at most 10 files (100 MB each). The whole repository above is submitted as **one zip archive** (`conveyor-monitor.zip`, without `.venv`, recorded videos or other large data), together with the GitHub link. The code is not squeezed into 10 files.

Model weights (`belt_obj_seg.pt`), `calibration.yaml`, sample frames and the evaluation report go in the **"Any other files"** field (also limited to 10 files, so zip the sample frames into one archive).

---

## 10. Tech Stack

| Concern | Choice | Reason |
|---|---|---|
| Language | Python 3.11 | Ecosystem; fast enough with vectorised OpenCV and NumPy |
| Vision core | OpenCV (`opencv-contrib-python` for ArUco) | Phase correlation, LK flow, homography, watershed, video IO |
| Numerics | NumPy, SciPy | Hungarian assignment, Theil–Sen regression, filters |
| Detector | Ultralytics YOLO11n-seg | Real-time instance segmentation; easy fine-tuning; ONNX/CoreML export |
| Acceleration | ONNX Runtime / CoreML (Mac) / CUDA (if available) | Keeps CPU-only frame rate at target |
| Labelling | Roboflow or CVAT + SAM 2 auto-masks | Fast mask annotation |
| Kalman | Small custom implementation (or `filterpy`) | Three-state belt filter |
| Dashboard | FastAPI + WebSocket + vanilla JS / Chart.js | Lightweight, live |
| Testing | pytest | Unit tests on synthetic data |
| Plots | matplotlib | Evaluation report figures |

---

## 11. Testing and Evaluation

### 11.1 Unit tests (synthetic, deterministic)

- **Belt speed:** shift a random texture by known sub-pixel amounts (and with added noise, brightness changes or partial masks). Assert that the estimated shift is within 0.1 px. Include zero shift (stop) and maximum shift.
- **Tracker:** synthetic boxes moving with a belt profile (run → decelerate → stop 3 s → restart → reverse), with dropped detections and a merge or split. Assert that IDs are kept.
- **Counter:** tracks crossing, jittering on the line, reversing, ID switching at the line. Assert the exact counts.
- **Object speed:** noisy trajectories with known slope, with irregular timestamps and outliers. Assert error below 2%.

### 11.2 Recorded test scenarios (each about 1–2 min, filmed with the real set-up)

| ID | Scenario | What it stresses |
|---|---|---|
| S1 | Steady speed, well-spaced objects | Baseline |
| S2 | Steady speed, **touching** objects (side by side and end to end) | Segmentation, no undercount |
| S3 | **Uneven spacing**: bursts of 4–5 then long gaps | No spacing assumptions |
| S4 | **Speed ramps**: slow → fast → slow | Belt speed tracking, prediction |
| S5 | **Stop and restart** (several stops, 2–10 s each) with objects on the belt | Confident zero, no recount after restart |
| S6 | **Reversal** | Direction handling, net counting |
| S7 | **Lighting**: room lights switched on and off, desk lamp moved, torch shadows, daylight curtain | Photometric robustness |
| S8 | **Slipping objects**: cans rolling, one object held still by hand while the belt runs | Object speed ≠ belt speed |
| S9 | **Hands and distractions**: placing and removing objects mid-belt, a hand waving over the belt | False positives |
| S10 | **Hard objects**: same colour as the belt, shiny, very small, very tall | Detector limits |
| S11 | **Long soak**: 10+ minutes mixing everything | Drift, memory leaks, stability |

### 11.3 Ground truth

- **Count:** watch each video at 0.5× and log the frame at which each object crosses the line (`tools/annotate_gt.py`, one key press per object).
- **Belt speed:**
  - Treadmill: the set speed (verified once, below).
  - Independent check: time the tape marker over a measured distance (e.g. 1.00 m) both with a stopwatch and frame by frame. Speed = distance / Δt.
  - Stop and start times: annotate the frames.
- **Object speed:** for a sample of about 30 objects, click the object's leading edge on frames about 0.5 s apart, convert with the homography and compute the speed. Compare with the system's reported value.

### 11.4 Metrics and report

`tools/evaluate.py` produces a Markdown or HTML report with:

- **Counting:** precision, recall, F1 per scenario; absolute count error; list of each miss or double count with a timestamp (so it can be reviewed in the video).
- **Belt speed:** MAE, RMSE, error percentage while running; stop-detection latency; plot of estimate vs. ground truth over time.
- **Object speed:** MAE and percentage error; scatter plot of predicted vs. true.
- **Performance:** FPS (mean and p5), latency (p50 and p95), time per stage.
- **Ablations** (to justify design choices):
  - Tracker with constant-velocity prediction vs. **belt-odometry prediction** on S4/S5 (expected: far fewer ID switches with odometry).
  - Classical detector vs. YOLO-seg on S2/S7/S10.
  - Speed lane vs. open-belt flow only on a plain belt.
  - With and without the duplicate guard on S2/S9.

---

## 12. Performance Budget

Target: 720p input at 30 FPS, so 33 ms per frame, on a laptop CPU.

| Stage | Budget |
|---|---|
| Capture and decode | (separate thread) |
| Rectify (warp) and normalise | 3 ms |
| Belt speed (phase correlation on strip + LK on about 200 points) | 4 ms |
| Detection (YOLO11n-seg at 640, ONNX/CoreML) | 15–20 ms |
| Tracking, counting, speed | < 1 ms |
| Overlay and HUD drawing | 3 ms |
| **Total** | **≈ 26–31 ms** |

If the detector is too slow on the available hardware:

1. Run detection on every 2nd frame, and on the frames in between, propagate tracks using belt odometry. Belt speed still runs every frame. Odometry makes this nearly lossless.
2. Reduce `imgsz` to 480, or crop to the belt ROI only.
3. Switch to the classical detector.

---

## 13. Milestones and Timeline

Assuming about 5–7 working days:

| Day | Milestone | Exit criterion |
|---|---|---|
| **D1** | Physical set-up built; camera mounted and locked; calibration tool; first recordings of S1–S5 | Rectified top-down view with ruler accurate to ±1% |
| **D2** | Belt speed estimator (phase correlation on the lane + Kalman + stop logic) and unit tests | Belt speed within 3% of ground truth on S1, S4, S5; stop shown as 0.0 |
| **D3** | Classical detector, belt-aware tracker, counter, object speed: **first full end-to-end version** with HUD | Correct counts on S1 and S3; video with overlay |
| **D4** | Record the remaining scenarios (S6–S11); dataset extraction and labelling; YOLO-seg fine-tuning; swap detector | YOLO mask mAP50 ≥ 0.9 on held-out session |
| **D5** | Edge cases: duplicate guard, reversal, lighting handling, DEGRADED state; evaluation script and first report | All targets in Section 1 met, or gaps understood |
| **D6** | Optimisation (ONNX/CoreML, frame skipping); dashboard (stretch); ablations | ≥ 25 FPS; ablation table |
| **D7** | Record final off-angle CCTV demo video; write README and results; zip the repository; write the "own words" answer personally | Every required form field filled |

**Order of priority if time is short:** working end-to-end loop with correct numbers on S1 → stop and restart (S5) → touching objects (S2) → lighting (S7) → everything else. The dashboard and ablations are optional.

---

## 14. Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Belt has no texture, so belt speed fails | High | High | Speed lane with markers (planned from day 1); object-consensus fallback |
| Auto-exposure cannot be locked on the chosen camera | Medium | Medium | Use phone app with manual mode or OBS; gain normalisation in software |
| Detector too slow on CPU | Medium | Medium | ONNX/CoreML export; detect every Nth frame with odometry propagation; classical fallback |
| Not enough labelled data | Low | Medium | SAM-assisted labelling; class-agnostic model; heavy augmentation |
| Motion blur at high speed | Medium | Medium | Short shutter plus more light; 60 FPS; train with blur augmentation |
| Perspective or height error in speeds | Medium | Low | Overhead mounting; contact-point position; measured in evaluation |
| DIY belt speed is uneven | Medium | Low (good for testing) | This actually exercises the system; ground truth from the tape marker |
| Frame drops from an IP camera | Medium | Low | Real timestamps; bounded queues; prefer USB / Continuity Camera |
| Over-tuning to the test videos | Medium | Medium | Split train/val/test by session; final evaluation on an unseen recording |

---

## 15. Deliverables and Demo Video Script

### 15.1 Submission package (mapped to the form fields)

| Form field | Required? | What goes in it |
|---|---|---|
| GitHub repository link | Optional | Public repo with the full tree (Section 9) and a short README |
| Upload your code | **Yes** (≤ 10 files, ≤ 100 MB each) | One zip of the full repository (Section 9.1) |
| Demo video | **Yes** (≤ 5 files, ≤ 1 GB each) | CCTV-like, **not 4K**, **slightly off-angle** (see 15.2) |
| Any other files | Optional (≤ 10 files) | Model weights, `calibration.yaml`, a zip of sample frames, the evaluation report |
| Plan of action (short) | **Yes** | A few lines; draft in 15.3 |
| In your own words | **Yes** | Written personally by the submitter, **not by AI**. Not drafted here on purpose. |

README quick start:
```bash
pip install -r requirements.txt
python tools/calibrate.py --source 0          # one-time
python -m conveyor --source 0                  # live
python -m conveyor --source data/videos/S5.mp4 --save-video out/S5.mp4
python tools/evaluate.py --run out/ --gt data/ground_truth/
```

**Video files to upload (up to 5):**
1. `demo_main.mp4`: the full storyboard (15.2), with the overlay output.
2. `raw_cctv_feed.mp4`: the same footage without overlays, so reviewers see what the camera actually captured.
3. `stress_stop_and_lighting.mp4` (optional): an unedited take of S5 and S7, showing that the main demo is not cherry-picked.

Export at 720p or 1080p, H.264, so each file stays well under 1 GB.

### 15.2 Demo video storyboard

| Time | Shot | What it shows |
|---|---|---|
| 0:00–0:20 | Physical set-up, then calibration (ArUco detected, rectified view) | The real set-up, top-down metric view |
| 0:20–0:50 | Steady run, spaced objects | Count increasing, per-object speeds, belt speed in mm/s and m/min |
| 0:50–1:20 | Touching objects and bursts | Separate masks and IDs; correct count |
| 1:20–1:55 | Belt slows, **stops**, restarts | Belt speed ramps to **0.0**, state STOPPED, IDs kept, no recount |
| 1:55–2:20 | Lights switched off and on, torch shadow | Numbers stay stable; confidence dips and recovers |
| 2:20–2:45 | Rolling can, object held by hand | Object speed ≠ belt speed; slip flag |
| 2:45–3:05 | Hand placing or removing objects, waving | No false counts |
| 3:05–3:30 | Dashboard and evaluation summary | The three numbers as a manager sees them; accuracy table |

All shots are filmed from the **same fixed, off-angle CCTV position**. The camera is not moved between scenarios, which is the strongest evidence that the calibration and pipeline hold up.

### 15.3 Draft for the "Plan of action (short)" field

> A fixed, off-angle CCTV-style camera (720p) watches the belt. A one-time homography (ArUco markers, or for an existing camera the two belt edges and their vanishing point) maps the belt plane to millimetres, and camera shake is removed by registering each frame to the calibrated reference. Belt speed comes from sub-pixel phase correlation on belt texture (or a random-dot speed strip), fused in a Kalman filter with a confident zero when stopped, and integrated into belt odometry. Objects are segmented (a fine-tuned YOLO-seg, or the prompt-free YOLOE model on unseen sites, distilled into a small fast model for the site) and tracked by a tracker that predicts every object with the measured belt displacement, so tracks survive slow-downs, stops, restarts and reversal. Each object is counted once at a virtual line (hysteresis, direction, belt-frame duplicate guard), and its own speed is a robust fit at its ground-contact point, so slipping or stuck objects show up. I tested it on a simulator with exact ground truth and on real public footage (parcels and airport baggage) scored against hand counts, including injected slow-down, stop and lighting changes.

Edit this to match your own wording before submitting.

---

## 16. Future Extensions

- **Multiple lanes or belts** from one camera (per-lane ROIs and counters).
- **Object size and dimension estimation** from masks (length and width in mm), plus height using a second camera or a depth camera.
- **Classification** (product type) and per-type counts; defect detection.
- **Jam and pile-up detection:** many objects with large negative slip in one place → alarm.
- **Edge deployment:** Jetson or Raspberry Pi 5 + Hailo, with an INT8-quantised model.
- **Integration:** publish counts and speeds over MQTT or OPC UA to the plant SCADA/MES; Grafana dashboard.
- **Self-calibration** from belt texture periodicity: the loop period of the belt gives its length, which confirms odometry.
- **Belt health:** detect speed oscillations (worn rollers, slipping drive) from the spectrum of `v_belt(t)`.

---

## 17. What Was Built and What Testing Changed

The design above was implemented as planned (`src/conveyor/`). Two kinds of test footage were used:

* **Simulator** (`tools/simulate.py`): exact ground truth for every scenario in Section 11.2. Classical detector 61/66 counts, YOLO11n-seg 66/66; belt speed error 0.1%, object speed error under 1%.
* **Real public footage** (no conveyor video dataset with ground truth exists, so free Pexels clips were hand-annotated): a parcel sorting belt (9 crossings), the same clip with injected slow-down, stop and dimmed lights (9), and an airport baggage belt with people walking past (21). Final result 39/39 counted, no false counts; slow-down read as 74 mm/s against a true 72; stop detected after 0.1 s and restart after 0.3 s; object speed within the hand-measured range.

Additions that real footage forced, beyond this plan:

| Plan assumed | Real footage showed | Added |
|---|---|---|
| Camera fixed (marker drift check only) | handheld / vibrating camera, up to 130 px drift | `stabilize.py`: LK registration of the static scene to the calibrated reference |
| ArUco markers available | existing cameras have none | `tools/calibrate_vp.py`: metric rectification from the belt edges' vanishing point |
| Detect on the rectified top-down image | from a low camera, tall boxes smear across the canvas | `detect/image_seg.py`: segment the camera image, clip to the belt plane, cut each footprint to a fixed depth behind its ground-contact edge |
| A trained detector for the objects | unknown objects on an unseen site | prompt-free YOLOE (open vocabulary), then `tools/distill.py` to a fast site-specific student |
| A painted speed lane | none on real belts | phase correlation on the belt's own texture; LK flow left out where tall objects leak into it |
| Odometry may trust a confident reading over the filter | one-frame outliers jumped odometry by 300 mm | only if two consecutive readings agree; filter reset only on consistent readings |

The full list of failures and fixes is in the README (*What real footage changed*).
