"""Belt-aware multi-object tracker (ByteTrack-style two-stage association).

The motion model is the measured belt displacement, not constant velocity:
    predicted_x = x + belt_dd + slip_v * dt
(slip_v is learned from the windowed object speed minus the windowed belt speed,
with a deadband, so objects that ride the belt are predicted by the belt alone.)
So tracks stay locked while the belt accelerates, brakes, stops or reverses,
and a lost track coasts exactly as the belt moves. Lost tracks expire after a
given *belt travel*, not wall time, so nothing is forgotten during a stop.

All coordinates are millimetres in the rectified belt frame.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import count as _count

import numpy as np
from scipy.optimize import linear_sum_assignment

from .calibration import Calibration
from .detect.base import Detection
from .object_speed import classify_status, mean_speed, robust_velocity

TENTATIVE, CONFIRMED, LOST = "tentative", "confirmed", "lost"


@dataclass
class Track:
    id: int
    box: np.ndarray                 # x1, y1, x2, y2 (mm)
    cx: float
    cy: float
    t_first: float
    D_first: float
    state: str = TENTATIVE
    hits: int = 1
    misses: int = 0
    lost_travel: float = 0.0
    t_last_seen: float = 0.0
    slip_v: float = 0.0
    score: float = 1.0
    contour_mm: np.ndarray | None = None
    history: deque = field(default_factory=lambda: deque(maxlen=2000))
    vx: float = 0.0
    vy: float = 0.0
    speed_se: float = float("inf")
    status: str = "riding"
    counted: bool = False
    side: int = 0                   # -1 upstream of the line, +1 downstream
    first_side: int = 0
    born_midbelt: bool = False
    last_obs_dx: float | None = None
    matched_this_frame: bool = False
    gx: float = 0.0                 # ground-contact point (used for speed)
    gy: float = 0.0
    last_seen_cx: float = 0.0       # centroid x when last actually observed

    def belt_frame_x(self, D: float) -> float:
        """Position on the belt itself; constant while the object rides the belt."""
        return self.cx - D

    @property
    def mean_speed(self) -> float:
        return mean_speed(self.history)


def ground_contact_point(contour: np.ndarray | None, centroid: tuple[float, float],
                         direction: np.ndarray | None, band_mm: float = 4.0) -> tuple[float, float]:
    """Point of the object's outline that lies on the belt, for speed measurement.

    From an off-angle camera, the silhouette on the belt plane is the footprint
    plus the projected top, and the top is pushed *away* from the camera (it
    appears to move faster: v * H / (H - h)). Along a fixed direction pointing
    toward the camera's ground point, the silhouette's extreme part therefore
    belongs to the footprint. Because the direction is fixed and the object
    only translates, it is the same physical point every frame, so its velocity
    is the object's true velocity.
    """
    if direction is None or contour is None or len(contour) < 3:
        return centroid
    P = np.asarray(contour, dtype=np.float64)
    # resample the outline densely so the selection does not depend on vertex spacing
    Q = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 1e-6:
        return centroid
    s = np.arange(0.0, cum[-1], 1.0)
    pts = np.stack([np.interp(s, cum, Q[:, 0]), np.interp(s, cum, Q[:, 1])], axis=1)
    proj = pts @ direction
    sel = pts[proj >= proj.max() - band_mm]
    g = sel.mean(axis=0)
    return float(g[0]), float(g[1])


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)


class BeltAwareTracker:
    def __init__(self, cfg: dict, speed_cfg: dict, calib: Calibration):
        self.calib = calib
        self.k = calib.mm_per_px
        self.conf_high = float(cfg.get("conf_high", 0.4))
        self.n_init = int(cfg.get("n_init", 3))
        self.tent_max_miss = int(cfg.get("tentative_max_misses", 1))
        self.max_lost_mm = float(cfg.get("max_lost_belt_mm", 250))
        self.max_lost_s = float(cfg.get("max_lost_s", 8.0))
        self.w_iou = float(cfg.get("iou_weight", 0.6))
        self.w_dist = float(cfg.get("dist_weight", 0.4))
        self.max_cost = float(cfg.get("max_cost", 0.85))
        self.min_gate = float(cfg.get("min_gate_mm", 40))
        self.gate_frac = float(cfg.get("gate_frac", 0.6))
        # "ground": associate on the ground-contact point (stable for tall objects seen from a low
        # camera, whose visible outline changes a lot); "centroid": mask centroid
        self.match_point = cfg.get("match_point", "centroid")
        # optional hard gate on the along-belt innovation: objects ride with the belt, so a
        # detection far ahead/behind the odometry prediction is another object
        self.x_gate = cfg.get("x_gate_mm")      # gate = max(min_gate, gate_frac * box diagonal)
        self.slip_gain = float(cfg.get("slip_gain", 0.3))
        self.max_slip = float(cfg.get("max_slip_mm_s", 400.0))
        self._belt_hist: deque = deque()
        self.edge_margin = float(cfg.get("edge_margin_mm", 8.0))
        self.ground_dir = None
        if calib.camera_ground_mm is not None:
            centre = np.array([calib.canvas_length_mm / 2, sum(calib.belt_y_mm) / 2])
            d = np.asarray(calib.camera_ground_mm, dtype=np.float64) - centre
            self.ground_dir = d / max(np.linalg.norm(d), 1e-6)
        self.window_s = float(speed_cfg.get("window_s", 0.5))
        self.min_points = int(speed_cfg.get("min_points", 4))
        self.slip_abs = float(speed_cfg.get("slip_flag_mm_s", 20))
        self.slip_ratio = float(speed_cfg.get("slip_flag_ratio", 0.10))
        self.tracks: list[Track] = []
        self.removed: list[Track] = []
        self._ids = _count(1)
        self.consensus_dx: list[float] = []

    # ------------------------------------------------------------------ helpers
    def _fully_visible(self, box) -> bool:
        """A partly visible object's centroid moves at the wrong speed: keep it out of speed history."""
        m = self.edge_margin
        return box[0] > m and box[2] < self.calib.canvas_length_mm - m

    def _det_mm(self, d: Detection):
        box = np.asarray(d.box_px, dtype=np.float64) * self.k
        cx, cy = d.centroid_px[0] * self.k, d.centroid_px[1] * self.k
        cont = d.contour_px * self.k if d.contour_px is not None else None
        gx, gy = ground_contact_point(cont, (cx, cy), self.ground_dir)
        return box, cx, cy, cont, gx, gy

    def _cost(self, tracks: list[Track], dets_mm: list) -> np.ndarray:
        if not tracks or not dets_mm:
            return np.zeros((len(tracks), len(dets_mm)))
        tb = np.array([t.box for t in tracks])
        db = np.array([d[0] for d in dets_mm])
        iou = iou_matrix(tb, db)
        if self.match_point == "ground":
            tc = np.array([[t.gx, t.gy] for t in tracks])
            dc = np.array([[d[4], d[5]] for d in dets_mm])
        else:
            tc = np.array([[t.cx, t.cy] for t in tracks])
            dc = np.array([[d[1], d[2]] for d in dets_mm])
        dist = np.linalg.norm(tc[:, None, :] - dc[None, :, :], axis=2)
        diag = np.hypot(tb[:, 2] - tb[:, 0], tb[:, 3] - tb[:, 1])
        gate = np.maximum(self.gate_frac * diag, self.min_gate)[:, None]
        cost = self.w_iou * (1 - iou) + self.w_dist * np.minimum(dist / gate, 1.0)
        cost[(iou <= 0) & (dist > gate)] = 1e6
        if self.x_gate:
            dx = np.abs(tc[:, None, 0] - dc[None, :, 0])
            cost[dx > float(self.x_gate)] = 1e6
        return cost

    def _match(self, tracks, dets_mm, det_idx):
        if not tracks or not det_idx:
            return [], list(range(len(tracks))), list(det_idx)
        sub = [dets_mm[i] for i in det_idx]
        cost = self._cost(tracks, sub)
        r, c = linear_sum_assignment(cost)
        matches, used_t, used_d = [], set(), set()
        for i, j in zip(r, c):
            if cost[i, j] <= self.max_cost:
                matches.append((i, det_idx[j]))
                used_t.add(i)
                used_d.add(det_idx[j])
        return (matches, [i for i in range(len(tracks)) if i not in used_t],
                [j for j in det_idx if j not in used_d])

    # ------------------------------------------------------------------ update
    def update(self, dets: list[Detection], belt_dd: float, t: float, dt: float, D: float,
               belt_v: float, belt_stopped: bool) -> list[Track]:
        self.removed = []
        self.consensus_dx = []
        dets_mm = [self._det_mm(d) for d in dets]
        scores = [d.score for d in dets]

        # 1. predict with belt odometry (+ learned slip)
        prev_cx = {}
        for tr in self.tracks:
            shift = belt_dd + tr.slip_v * dt
            prev_cx[tr.id] = tr.gx
            tr.cx += shift
            tr.gx += shift
            tr.box = tr.box + np.array([shift, 0, shift, 0])
            if tr.contour_mm is not None:
                tr.contour_mm = tr.contour_mm + np.array([shift, 0])
            tr.matched_this_frame = False

        # 2. two-stage association: confirmed/lost first with high-score dets, then low
        high = [i for i, s in enumerate(scores) if s >= self.conf_high]
        low = [i for i, s in enumerate(scores) if s < self.conf_high]
        primary = [tr for tr in self.tracks if tr.state != TENTATIVE]
        m1, un_t1, un_d1 = self._match(primary, dets_mm, high)
        rest = [primary[i] for i in un_t1]
        m2, un_t2, _ = self._match(rest, dets_mm, low)
        tent = [tr for tr in self.tracks if tr.state == TENTATIVE]
        m3, un_t3, un_d3 = self._match(tent, dets_mm, un_d1)

        matched_pairs = [(primary[i], j) for i, j in m1] + [(rest[i], j) for i, j in m2] + \
                        [(tent[i], j) for i, j in m3]
        for tr, j in matched_pairs:
            box, cx, cy, cont, gx, gy = dets_mm[j]
            tr.last_obs_dx = gx - prev_cx[tr.id]
            tr.box, tr.cx, tr.cy, tr.contour_mm, tr.gx, tr.gy = box, cx, cy, cont, gx, gy
            tr.last_seen_cx = cx
            tr.score = scores[j]
            tr.hits += 1
            tr.misses = 0
            tr.lost_travel = 0.0
            tr.t_last_seen = t
            tr.matched_this_frame = True
            if self._fully_visible(box):
                tr.history.append((t, gx, gy))
            if tr.state == TENTATIVE and tr.hits >= self.n_init:
                tr.state = CONFIRMED
            elif tr.state == LOST:
                tr.state = CONFIRMED

        # 3. unmatched tracks
        for tr in [rest[i] for i in un_t2] + [tent[i] for i in un_t3]:
            tr.misses += 1
            tr.last_obs_dx = None
            if tr.state == TENTATIVE:
                if tr.misses > self.tent_max_miss:
                    tr.state = "dead"
                continue
            tr.state = LOST
            tr.lost_travel += abs(belt_dd)
            if (tr.lost_travel > self.max_lost_mm or t - tr.t_last_seen > self.max_lost_s
                    or tr.cx > self.calib.exit_x_mm + 0.5 * (self.calib.canvas_length_mm - self.calib.exit_x_mm)
                    or tr.cx < -50):
                tr.state = "dead"

        # 4. births from unmatched high-score detections
        for j in un_d3:
            box, cx, cy, cont, gx, gy = dets_mm[j]
            tr = Track(id=next(self._ids), box=box, cx=cx, cy=cy, t_first=t, D_first=D,
                       t_last_seen=t, score=scores[j], contour_mm=cont, gx=gx, gy=gy, last_seen_cx=cx)
            tr.born_midbelt = cx > self.calib.entry_x_mm and cx < self.calib.exit_x_mm
            if self._fully_visible(box):
                tr.history.append((t, gx, gy))
            tr.matched_this_frame = True
            if self.n_init <= 1:
                tr.state = CONFIRMED
            self.tracks.append(tr)

        # 5. speeds, slip, status, consensus for the belt estimator
        # Compare each object's windowed speed with the belt speed averaged over the
        # same window, so a lagging window during acceleration is not "slip".
        self._belt_hist.append((t, belt_v))
        while self._belt_hist and t - self._belt_hist[0][0] > self.window_s:
            self._belt_hist.popleft()
        belt_win = float(np.mean([v for _, v in self._belt_hist]))
        for tr in self.tracks:
            if tr.state == "dead":
                continue
            if tr.matched_this_frame and len(tr.history) >= 2:
                vx, vy, se, n = robust_velocity(tr.history, self.window_s, self.min_points)
                if n >= self.min_points:
                    tr.vx, tr.vy, tr.speed_se = vx, vy, se
                    rel = vx - belt_win
                    thr = max(self.slip_abs, self.slip_ratio * abs(belt_win))
                    target = 0.0 if abs(rel) <= thr else float(np.clip(rel, -self.max_slip, self.max_slip))
                    tr.slip_v += self.slip_gain * (target - tr.slip_v)
                else:
                    tr.vx = belt_v + tr.slip_v      # not enough clean samples yet: belt prediction
            else:
                tr.vx = belt_v + tr.slip_v
            if belt_stopped and abs(tr.vx) < self.slip_abs:
                tr.vx = 0.0                     # object resting on a stopped belt
            tr.status = classify_status(tr.vx, belt_win if not belt_stopped else 0.0, belt_stopped,
                                        self.slip_abs, self.slip_ratio)
            if (tr.state == CONFIRMED and tr.matched_this_frame and tr.last_obs_dx is not None
                    and abs(tr.slip_v) < self.slip_abs):
                self.consensus_dx.append(tr.last_obs_dx)

        self.removed = [tr for tr in self.tracks if tr.state == "dead"]
        self.tracks = [tr for tr in self.tracks if tr.state != "dead"]
        return self.tracks

    @property
    def confirmed(self) -> list[Track]:
        return [t for t in self.tracks if t.state in (CONFIRMED, LOST)]
