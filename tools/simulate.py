#!/usr/bin/env python
"""Render a synthetic, CCTV-like, off-angle conveyor video with exact ground truth.

Used to develop and regression-test the pipeline before (and alongside) real
footage. The scene is built on the belt plane in millimetres (1 mm = 1 px),
then projected into a 1280x720 camera with a perspective homography, so the
whole calibrate -> run -> evaluate loop is exercised, ArUco markers included.

What the default scenario contains (60 s):
  * belt speed profile: steady, ramp up, ramp down, full stop (4 s), restart,
    short reversal, restart at a new speed
  * uneven spacing: bursts, normal gaps, long gaps
  * touching objects: side by side and nose to tail
  * a can that slips (moves at 75% of belt speed)
  * an object placed mid-belt by hand, an object removed by hand,
    a hand waving over the belt
  * an object almost the colour of the belt, a shiny object, tall objects
    (perspective "lean" from the off-angle camera)
  * lighting: slow daylight drift, lights switched off for 4 s, a moving
    shadow, mains flicker, vignetting, sensor noise, video compression

    python tools/simulate.py --out data/videos/sim_full.mp4 --gt data/ground_truth/sim_full.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

L, W = 1200, 600                      # belt-plane canvas, mm
BELT_Y = (60, 540)
LANE_Y = (475, 525)
GUIDE_Y = (462, 469)
OBJ_Y = (90, 452)
LOOP = 5000                           # belt loop length, mm
NADIR = np.array([900.0, 1500.0])     # point on the belt plane below the camera
CAM_H = 1800.0                        # camera height above the belt, mm
IMG_SIZE = (1280, 720)
IMG_CORNERS = np.float32([(230, 190), (1090, 150), (1230, 650), (70, 610)])
MARKERS = {0: (40, 30), 1: (1160, 30), 2: (1160, 570), 3: (40, 570)}
MARKER_MM = 44
COUNT_LINE_X = 650

PROFILES = {
    "full": [(0, 180), (8, 180), (11, 320), (19, 320), (22, 0), (26, 0), (28, 220), (40, 220),
             (41.5, -120), (43.5, -120), (45, 250), (60, 250)],
    "steady": [(0, 200), (60, 200)],
    "stopgo": [(0, 200), (6, 200), (7, 0), (11, 0), (12, 250), (20, 250), (20.5, 0), (24, 0), (25, 150),
               (40, 150)],
}

PALETTE = {
    "cardboard": (80, 135, 185), "red": (50, 50, 200), "blue": (190, 110, 40), "green": (70, 160, 60),
    "yellow": (60, 200, 225), "white": (225, 225, 220), "orange": (40, 130, 235), "purple": (150, 60, 120),
    "black": (32, 30, 34), "teal": (150, 150, 40), "pink": (170, 130, 230),
}
BELT_LIKE = (64, 62, 62)


@dataclass
class SimObject:
    id: int
    kind: str
    footprint: np.ndarray            # polygon relative to centre, mm
    colour: tuple
    height: float
    y: float
    D_spawn: float = 0.0
    ride: float = 1.0
    t_appear: float | None = None    # placed by hand
    x_place: float | None = None
    t_remove: float | None = None    # removed by hand
    shiny: bool = False
    special: str = ""
    ext_x: float = field(init=False)

    def __post_init__(self):
        self.ext_x = float(self.footprint[:, 0].max() - self.footprint[:, 0].min())

    def x_at(self, t: float, D: float, D_at) -> float:
        if self.t_appear is not None:
            return self.x_place + self.ride * (D - D_at(self.t_appear))
        return self.ride * (D - self.D_spawn) - self.ext_x / 2

    def exists(self, t: float) -> bool:
        if self.t_appear is not None and t < self.t_appear:
            return False
        if self.t_remove is not None and t >= self.t_remove:
            return False
        return True


# ------------------------------------------------------------------ shapes
def box_shape(w, h, angle_deg=0.0):
    pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    a = np.deg2rad(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return pts @ R.T


def circle_shape(r, n=28):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def blob_shape(rng, r, n=24):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = r * (1 + 0.18 * np.sin(3 * a + rng.uniform(0, 6)) + 0.08 * np.sin(5 * a + rng.uniform(0, 6)))
    return np.stack([rr * np.cos(a), rr * 0.8 * np.sin(a)], 1)


def raise_points(pts, h):
    """Project points at height h onto the belt plane as seen from the camera."""
    return NADIR + (pts - NADIR) * CAM_H / (CAM_H - h)


# ------------------------------------------------------------------ scenario
class BeltProfile:
    def __init__(self, keyframes, duration):
        ts, vs = zip(*keyframes)
        self.ts, self.vs = np.array(ts, float), np.array(vs, float)
        self.grid = np.arange(0, duration + 2.0, 0.001)
        v = np.interp(self.grid, self.ts, self.vs)
        self.D_grid = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2 * 0.001)])

    def v(self, t):
        return float(np.interp(t, self.ts, self.vs))

    def D(self, t):
        return float(np.interp(t, self.grid, self.D_grid))

    def t_for_D(self, target):
        idx = np.searchsorted(np.maximum.accumulate(self.D_grid), target)
        return float(self.grid[min(idx, len(self.grid) - 1)])


def make_objects(rng, prof: BeltProfile, duration, scenario):
    D_total = prof.D(duration)
    objs: list[SimObject] = []
    nid = [1]

    def new(kind=None, colour=None, y=None, angle=None, **kw):
        kind = kind or rng.choice(["box", "box", "box", "can", "blob"])
        if kind == "box":
            fp = box_shape(rng.uniform(65, 150), rng.uniform(55, 125), rng.uniform(-20, 20) if angle is None else angle)
            height = rng.uniform(30, 140)
        elif kind == "can":
            fp = circle_shape(rng.uniform(32, 48))
            height = rng.uniform(60, 120)
        else:
            fp = blob_shape(rng, rng.uniform(38, 58))
            height = rng.uniform(30, 70)
        colour = colour or PALETTE[rng.choice(list(PALETTE))]
        hy = (fp[:, 1].max() - fp[:, 1].min()) / 2
        if y is None:
            y = rng.uniform(OBJ_Y[0] + hy, OBJ_Y[1] - hy)
        o = SimObject(nid[0], kind, fp, colour, height, y, **kw)
        nid[0] += 1
        return o

    D_s = 60.0
    i = 0
    special_plan = {3: "touch_side", 5: "touch_end", 7: "slip", 9: "quiet_gap", 11: "belt_like",
                    12: "touch_side", 14: "shiny", 15: "remove", 17: "touch_end", 19: "burst", 22: "touch_side"}
    placed_gap = None
    while D_s < D_total - 200:
        sp = special_plan.get(i, "") if scenario == "full" else ""
        gap = float(rng.choice([rng.uniform(150, 450), rng.uniform(150, 650), rng.uniform(60, 140)],
                               p=[0.5, 0.35, 0.15]))
        if sp == "touch_side":
            a = new("box", angle=0.0, y=-1)
            b = new("box", angle=0.0, y=-1)
            ha = (a.footprint[:, 1].max() - a.footprint[:, 1].min()) / 2
            hb = (b.footprint[:, 1].max() - b.footprint[:, 1].min()) / 2
            a.y = rng.uniform(OBJ_Y[0] + ha, OBJ_Y[1] - 2 * hb - ha)
            b.y = a.y + ha + hb
            a.D_spawn = D_s
            b.D_spawn = D_s                                    # leading edges aligned
            a.special = b.special = "touching_side_by_side"
            objs += [a, b]
            D_s += max(a.ext_x, b.ext_x) + gap
        elif sp == "touch_end":
            a = new("box", angle=0.0)
            b = new("box", angle=0.0)
            a.D_spawn = D_s
            b.D_spawn = D_s + a.ext_x
            a.special = b.special = "touching_nose_to_tail"
            objs += [a, b]
            D_s += a.ext_x + b.ext_x + gap
        elif sp == "slip":
            o = new("can", colour=PALETTE["red"], ride=0.75, special="slipping_can")
            o.D_spawn = D_s
            objs.append(o)
            D_s += o.ext_x + 1400
        elif sp == "quiet_gap":
            placed_gap = D_s + 550           # belt coordinate of the gap centre
            D_s += 1100
        elif sp == "burst":
            for _ in range(4):
                o = new()
                o.D_spawn = D_s
                o.special = "burst"
                objs.append(o)
                D_s += o.ext_x + rng.uniform(25, 60)
            D_s += 900
        else:
            colour = BELT_LIKE if sp == "belt_like" else (PALETTE["white"] if sp == "shiny" else None)
            o = new(colour=colour, shiny=(sp == "shiny"), special={"belt_like": "belt_coloured",
                                                                   "shiny": "shiny", "remove": "removed_by_hand"}.get(sp, ""))
            o.D_spawn = D_s
            objs.append(o)
            D_s += o.ext_x + gap
        i += 1

    hands = []
    if scenario == "full":
        if placed_gap is not None:
            # the gap's centre is at x = D - placed_gap; place an object when it reaches x = 330
            t_a = prof.t_for_D(placed_gap + 330)
            o = new("box", colour=PALETTE["green"], angle=10.0, y=260.0, special="placed_mid_belt")
            o.t_appear, o.x_place = t_a, 330.0
            objs.append(o)
            hands.append(("place", t_a, o))
        for o in objs:
            if o.special == "removed_by_hand":
                # remove when the centre reaches x = 380 (upstream of the count line)
                t_r = prof.t_for_D(o.D_spawn + o.ext_x / 2 + 380)
                o.t_remove = t_r
                hands.append(("remove", t_r, o))
                break
        hands.append(("wave", 15.5, None))
    return objs, hands


# ------------------------------------------------------------------ rendering
def make_aruco(marker_id, size_px):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.generateImageMarker(d, marker_id, size_px)


def build_static(rng):
    img = np.zeros((W, L, 3), np.uint8)
    rail = np.full((W, L, 3), (105, 110, 115), np.uint8)
    rail = cv2.add(rail, rng.normal(0, 4, rail.shape).astype(np.int16).clip(0, 255).astype(np.uint8), dtype=cv2.CV_8U)
    img[:] = rail
    for x in range(30, L, 120):
        for y in (12, 48, 552, 588):
            cv2.circle(img, (x + 50, y), 4, (150, 155, 160), -1, cv2.LINE_AA)
    for mid, (cx, cy) in MARKERS.items():
        q = 56
        cv2.rectangle(img, (cx - q // 2, cy - q // 2), (cx + q // 2, cy + q // 2), (235, 235, 235), -1)
        m = make_aruco(mid, MARKER_MM)
        img[cy - MARKER_MM // 2: cy - MARKER_MM // 2 + MARKER_MM, cx - MARKER_MM // 2: cx - MARKER_MM // 2 + MARKER_MM] = \
            cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    return img


def build_belt_texture(rng, base_level: float = 54.0):
    h = BELT_Y[1] - BELT_Y[0]
    base = rng.normal(0, 7, (h, LOOP)).astype(np.float32)
    base = cv2.GaussianBlur(base, (3, 3), 0.8)
    scuff = np.zeros((h, LOOP), np.float32)
    for _ in range(120):
        cv2.ellipse(scuff, (int(rng.uniform(0, LOOP)), int(rng.uniform(0, h))),
                    (int(rng.uniform(10, 60)), int(rng.uniform(3, 15))), rng.uniform(0, 180), 0, 360,
                    float(rng.uniform(-8, 8)), -1)
    scuff = cv2.GaussianBlur(scuff, (0, 0), 4)
    g = base_level + base + scuff
    for u in (1000, 3500):            # belt splice seams
        g[:, u:u + 6] += 10
    tex = np.stack([g + 3, g, g - 2], axis=2)
    l0, l1 = LANE_Y[0] - BELT_Y[0], LANE_Y[1] - BELT_Y[0]
    lane = np.full((l1 - l0, LOOP), 38, np.float32) + rng.normal(0, 4, (l1 - l0, LOOP))
    for _ in range(int(LOOP * (l1 - l0) / 90)):
        cv2.circle(lane, (int(rng.uniform(0, LOOP)), int(rng.uniform(0, l1 - l0))), int(rng.integers(2, 5)),
                   float(rng.uniform(180, 240)), -1, cv2.LINE_AA)
    tex[l0:l1] = lane[..., None]
    return np.clip(tex, 0, 255).astype(np.uint8)


def draw_poly(img, pts, colour):
    cv2.fillPoly(img, [np.round(pts * 16).astype(np.int32)], colour, cv2.LINE_AA, shift=4)


def draw_object(img, centre, o: SimObject):
    foot = o.footprint + centre
    top = raise_points(foot, o.height)
    hull = cv2.convexHull(np.vstack([foot, top]).astype(np.float32)).reshape(-1, 2)
    side = tuple(int(c * 0.62) for c in o.colour)
    draw_poly(img, hull, side)
    draw_poly(img, top, o.colour)
    if o.kind == "box":           # packing tape stripe
        c = top.mean(axis=0)
        d = top[1] - top[0]
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
        e = top[3] - top[0]
        stripe = np.array([c - e / 2 + n * 6, c + e / 2 + n * 6, c + e / 2 - n * 6, c - e / 2 - n * 6])
        draw_poly(img, stripe, tuple(min(255, int(ch * 1.15) + 10) for ch in o.colour))
    if o.kind == "can":
        cv2.circle(img, tuple(np.round(top.mean(axis=0)).astype(int)), int(o.ext_x * 0.33),
                   tuple(int(ch * 0.85) for ch in o.colour), 2, cv2.LINE_AA)
    if o.shiny:
        c = top.mean(axis=0) + np.array([-10, -8])
        cv2.ellipse(img, tuple(np.round(c).astype(int)), (14, 7), 30, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)


def draw_hand(img, hx, hy):
    skin = (125, 160, 205)
    arm = np.array([[hx - 34, hy + 30], [hx + 34, hy + 30], [hx + 50, W + 120], [hx - 50, W + 120]], float)
    palm = cv2.ellipse2Poly((int(hx), int(hy)), (42, 52), 0, 0, 360, 10).astype(float)
    fingers = [np.array([[hx + dx - 8, hy - 40], [hx + dx + 8, hy - 40], [hx + dx + 8, hy - 40 - fl],
                         [hx + dx - 8, hy - 40 - fl]], float) for dx, fl in ((-27, 45), (-9, 55), (9, 52), (27, 42))]
    for poly, h in [(arm, 260)] + [(palm, 220)] + [(f, 215) for f in fingers]:
        draw_poly(img, raise_points(poly, h), tuple(int(c * 0.8) for c in skin))
        draw_poly(img, raise_points(poly, h + 15), skin)


def hand_position(hands, t, objs_pos):
    """Hand animation: reach in from the camera side, stay, withdraw."""
    for kind, t_ev, o in hands:
        if kind == "wave":
            if t_ev <= t <= t_ev + 2.5:
                s = (t - t_ev) / 2.5
                return 280 + 60 * np.sin(s * 2 * np.pi * 2), 700 - 450 * np.sin(s * np.pi)
        else:
            if t_ev - 0.9 <= t <= t_ev + 0.9:
                s = (t - (t_ev - 0.9)) / 1.8
                if o.id in objs_pos:
                    x, y = objs_pos[o.id]
                else:
                    x, y = (o.x_place or 380), o.y
                return x, y + (1 - np.sin(s * np.pi)) * 500 + 20
    return None


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/videos/sim_full.mp4")
    ap.add_argument("--gt", default="data/ground_truth/sim_full.json")
    ap.add_argument("--scenario", default="full", choices=sorted(PROFILES))
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-lighting", action="store_true", help="disable lighting disturbances")
    ap.add_argument("--dataset", default=None,
                    help="also write rectified frames + exact YOLO-seg labels to DIR/images|labels/<split>")
    ap.add_argument("--split", default="train", help="dataset split name (train / val)")
    ap.add_argument("--label-every", type=int, default=6, help="dataset: label every N-th frame")
    ap.add_argument("--no-video", action="store_true", help="dataset mode: skip writing the video")
    ap.add_argument("--randomize", action="store_true",
                    help="vary camera angle and belt shade (for training data diversity)")
    ap.add_argument("--mm-per-px", type=float, default=2.0, help="dataset: rectified resolution")
    args = ap.parse_args()

    keyframes = PROFILES[args.scenario]
    duration = args.duration or keyframes[-1][0]
    rng = np.random.default_rng(args.seed)
    prof = BeltProfile(keyframes, duration)
    objs, hands = make_objects(rng, prof, duration, args.scenario)
    static = build_static(rng)
    tex = build_belt_texture(rng)
    corners = IMG_CORNERS
    if args.randomize:
        corners = (IMG_CORNERS + rng.uniform(-45, 45, IMG_CORNERS.shape)).astype(np.float32)
        tex = build_belt_texture(rng, base_level=float(rng.uniform(42, 72)))
    H_w2i = cv2.getPerspectiveTransform(np.float32([[0, 0], [L, 0], [L, W], [0, W]]), corners)
    k = args.mm_per_px
    M_rect = np.diag([1 / k, 1 / k, 1.0]) @ np.linalg.inv(H_w2i)        # camera px -> rectified px
    rect_size = (int(L / k), int(W / k))
    canvas_poly = np.float32([[0, 0], [L, 0], [L, W], [0, W]])
    if args.dataset:
        for sub in ("images", "labels"):
            Path(args.dataset, sub, args.split).mkdir(parents=True, exist_ok=True)
    n_labelled = 0

    bh = BELT_Y[1] - BELT_Y[0]
    xs = np.arange(L, dtype=np.float32)
    map_y = np.repeat(np.arange(bh, dtype=np.float32)[:, None], L, axis=1)
    yy, xx = np.mgrid[0:IMG_SIZE[1], 0:IMG_SIZE[0]].astype(np.float32)
    r2 = ((xx - IMG_SIZE[0] / 2) ** 2 + (yy - IMG_SIZE[1] / 2) ** 2) / (IMG_SIZE[0] / 2) ** 2
    vignette = (1 - 0.22 * r2)[..., None]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    vw = None if args.no_video else cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, IMG_SIZE)
    n_frames = int(round(duration * args.fps))
    traj = {o.id: [] for o in objs}
    light = not args.no_lighting

    for fi in range(n_frames):
        t = fi / args.fps
        D = prof.D(t)
        want_label = bool(args.dataset) and fi % args.label_every == 0
        if vw is None and not want_label:
            for o in objs:                       # keep trajectories for ground truth
                if o.exists(t):
                    traj[o.id].append((t, o.x_at(t, D, prof.D)))
            continue
        top = static.copy()
        map_x = np.repeat(((xs - D) % LOOP)[None, :], bh, axis=0).astype(np.float32)
        top[BELT_Y[0]:BELT_Y[1]] = cv2.remap(tex, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        top[GUIDE_Y[0]:GUIDE_Y[1]] = (170, 172, 168)
        top[GUIDE_Y[1]:GUIDE_Y[1] + 2] = (95, 95, 95)

        visible = []
        pos = {}
        for o in objs:
            if not o.exists(t):
                continue
            x = o.x_at(t, D, prof.D)
            pos[o.id] = (x, o.y)
            traj[o.id].append((t, x))
            if -200 < x < L + 200:
                visible.append((np.linalg.norm(np.array([x, o.y]) - NADIR), o, x))
        for _, o, x in sorted(visible, key=lambda v: -v[0]):
            draw_object(top, np.array([x, o.y]), o)
        hp = hand_position(hands, t, pos)
        if hp is not None:
            draw_hand(top, hp[0], hp[1])

        cam = cv2.warpPerspective(top, H_w2i, IMG_SIZE, flags=cv2.INTER_LINEAR, borderValue=(72, 78, 76))
        f = cam.astype(np.float32) * vignette
        if light:
            gain = 1 + 0.10 * np.sin(2 * np.pi * t / 37.0) + 0.015 * rng.standard_normal()
            if args.scenario == "full" and 31.0 <= t < 35.0:
                gain *= 0.5
                f[..., 0] *= 1.06
            f *= gain
            if args.scenario == "full" and 50.0 <= t <= 53.5:
                s = (t - 50.0) / 3.5
                sh = np.zeros(IMG_SIZE[::-1], np.float32)
                cv2.ellipse(sh, (int(-250 + s * 1800), 420), (230, 340), 15, 0, 360, 1.0, -1)
                sh = cv2.GaussianBlur(sh, (0, 0), 35)
                f *= (1 - 0.45 * sh)[..., None]
        f += rng.normal(0, 2.5, f.shape)
        f = cv2.GaussianBlur(f, (3, 3), 0.6)
        frame_u8 = np.clip(f, 0, 255).astype(np.uint8)
        if vw is not None:
            vw.write(frame_u8)
        if want_label:
            rect = cv2.warpPerspective(frame_u8, M_rect, rect_size, flags=cv2.INTER_LINEAR)
            lines = []
            for _, o, x in visible:
                foot = o.footprint + np.array([x, o.y])
                hull = cv2.convexHull(np.vstack([foot, raise_points(foot, o.height)]).astype(np.float32))
                area, poly = cv2.intersectConvexConvex(hull.reshape(-1, 2), canvas_poly)
                if poly is None or area < 300:
                    continue
                norm = np.clip(poly.reshape(-1, 2) / np.array([L, W]), 0, 1)
                lines.append("0 " + " ".join(f"{v:.5f}" for v in norm.ravel()))
            name = f"sim{args.seed}_{fi:05d}"
            cv2.imwrite(str(Path(args.dataset, "images", args.split, name + ".jpg")), rect,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            Path(args.dataset, "labels", args.split, name + ".txt").write_text("\n".join(lines))
            n_labelled += 1
        if fi % 300 == 0:
            print(f"frame {fi}/{n_frames}  t={t:5.1f}s  belt={prof.v(t):6.1f} mm/s  objects on screen={len(visible)}")
    if vw is not None:
        vw.release()
    if args.dataset:
        print(f"dataset: {n_labelled} labelled rectified frames -> {args.dataset} ({args.split})")
        if args.no_video:
            return

    # ---------------------------------------------------------------- ground truth
    crossings = []
    objects_gt = []
    for o in objs:
        tr = np.array(traj[o.id])
        if len(tr) < 2:
            continue
        ts, xs_ = tr[:, 0], tr[:, 1]
        first_cross = None
        for k in range(1, len(tr)):
            a, b = xs_[k - 1] - COUNT_LINE_X, xs_[k] - COUNT_LINE_X
            if a < 0 <= b or a >= 0 > b:
                tc = ts[k - 1] + (ts[k] - ts[k - 1]) * (-a / (b - a) if b != a else 0)
                d = 1 if b >= 0 else -1
                crossings.append({"t": round(float(tc), 4), "object_id": o.id, "direction": d})
                if d == 1 and first_cross is None:
                    first_cross = float(tc)
        vis = (xs_ >= 0) & (xs_ <= L)
        mean_vis = None
        if vis.sum() >= 2:
            tv, xv = ts[vis], xs_[vis]
            mean_vis = float((xv[-1] - xv[0]) / (tv[-1] - tv[0])) if tv[-1] > tv[0] else None
        at_cross = None
        if first_cross is not None:
            tt = np.linspace(first_cross - 0.25, first_cross + 0.25, 21)
            at_cross = float(np.mean([o.ride * prof.v(x) for x in tt]))
        objects_gt.append({"id": o.id, "kind": o.kind, "special": o.special, "ride": o.ride,
                           "height_mm": round(o.height, 1), "y_mm": round(o.y, 1),
                           "first_cross_t": first_cross, "speed_at_cross_mm_s": at_cross,
                           "mean_speed_visible_mm_s": mean_vis})
    crossings.sort(key=lambda c: c["t"])
    ts_frames = np.arange(n_frames) / args.fps
    v_frames = [prof.v(t) for t in ts_frames]
    stops, s0 = [], None
    for t, v in zip(ts_frames, v_frames):
        if abs(v) < 6 and s0 is None:
            s0 = float(t)
        elif abs(v) >= 6 and s0 is not None:
            stops.append([s0, float(t)])
            s0 = None
    if s0 is not None:
        stops.append([s0, float(ts_frames[-1])])
    gt = {
        "video": args.out, "scenario": args.scenario, "seed": args.seed, "fps": args.fps,
        "duration_s": duration, "frames": n_frames, "count_line_x_mm": COUNT_LINE_X,
        "final_count": int(sum(c["direction"] for c in crossings)),
        "crossings": crossings,
        "objects": objects_gt,
        "belt": {"t": [round(float(t), 4) for t in ts_frames], "v_mm_s": [round(v, 3) for v in v_frames],
                 "D_mm": [round(prof.D(t), 3) for t in ts_frames]},
        "stops": stops,
        "events": {"lights_off": [31.0, 35.0] if args.scenario == "full" else None,
                   "shadow": [50.0, 53.5] if args.scenario == "full" else None,
                   "hands": [{"kind": k, "t": round(te, 3), "object_id": o.id if o else None} for k, te, o in hands]},
        "camera_H_world_to_image": H_w2i.tolist(),
        "aruco_markers_mm": {str(k): list(v) for k, v in MARKERS.items()},
    }
    Path(args.gt).parent.mkdir(parents=True, exist_ok=True)
    with open(args.gt, "w") as f:
        json.dump(gt, f)
    print(f"wrote {args.out} ({n_frames} frames) and {args.gt}: {len(objs)} objects, "
          f"true final count = {gt['final_count']}, stops = {stops}")


if __name__ == "__main__":
    main()
