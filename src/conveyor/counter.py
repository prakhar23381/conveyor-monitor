"""Line-crossing counter: each physical object is counted once.

* Hysteresis band around the line: a track must go from clearly upstream
  (x < line - h) to clearly downstream (x > line + h).
* Direction-aware: an upstream crossing is logged as a reversal. In ``net``
  mode it also takes the object back off the count (so back-and-forth = 1).
* Belt-frame duplicate guard: an object riding the belt keeps a constant
  belt-frame position (x - D). A new track crossing at the same belt-frame
  position as a recently counted object is the same physical object after an
  ID switch, and is not counted again.
* Exit fallback: a confirmed track that disappears beyond the line without a
  registered crossing (missed detections at the line) is still counted.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import Calibration
from .tracker import Track


@dataclass
class CountEvent:
    kind: str          # count | reverse | duplicate | fallback
    t: float
    track_id: int
    count: int
    x_b: float
    y: float
    speed_mm_s: float          # mean over the object's visible trajectory
    speed_live_mm_s: float     # windowed speed at the moment of crossing
    speed_se: float
    belt_mm_s: float
    slip_mm_s: float
    status: str
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "extra"}
        d.update(self.extra)
        return d


class LineCounter:
    def __init__(self, cfg: dict, calib: Calibration):
        self.line = float(calib.count_line_x_mm)
        self.h = float(cfg.get("hysteresis_mm", 15))
        self.mode = cfg.get("mode", "net")
        self.dup_x = float(cfg.get("dup_guard_mm", 40))
        self.dup_y = float(cfg.get("dup_guard_y_mm", 30))
        self.dup_mem_s = float(cfg.get("dup_memory_s", 30.0))
        self.dup_contain = float(cfg.get("dup_containment", 0.5))
        self.fallback_min_hits = int(cfg.get("fallback_min_hits", 8))
        self.fallback_near = float(cfg.get("fallback_last_seen_mm", 120))
        self.count = 0
        self.forward = 0
        self.backward = 0
        self.duplicates = 0
        self.fallbacks = 0
        self.recent: deque = deque()      # (t, x_b, y, track_id)
        self.count_times: deque = deque(maxlen=10000)

    def _side(self, x: float, prev: int) -> int:
        if x < self.line - self.h:
            return -1
        if x > self.line + self.h:
            return 1
        return prev

    def _event(self, kind, tr: Track, t, D, belt_v) -> CountEvent:
        t_first = tr.history[0][0] if tr.history else tr.t_first
        return CountEvent(kind, t, tr.id, self.count, tr.cx - D, tr.cy, tr.mean_speed, tr.vx,
                          tr.speed_se, belt_v, tr.vx - belt_v, tr.status,
                          extra={"t_first": t_first, "midbelt_birth": tr.born_midbelt})

    @staticmethod
    def _belt_hull(tr: Track, D: float) -> np.ndarray:
        """Convex outline of the object in belt coordinates (box corners if no contour)."""
        if tr.contour_mm is not None and len(tr.contour_mm) >= 3:
            pts = np.asarray(tr.contour_mm, dtype=np.float32)
        else:
            x1, y1, x2, y2 = tr.box
            pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        pts = pts - np.array([D, 0], dtype=np.float32)
        return cv2.convexHull(pts).reshape(-1, 2)

    @staticmethod
    def _overlap_ratio(a: np.ndarray, b: np.ndarray) -> float:
        """Intersection area / smaller area of two convex polygons."""
        area_a, area_b = cv2.contourArea(a), cv2.contourArea(b)
        if min(area_a, area_b) <= 1e-6:
            return 0.0
        inter, _ = cv2.intersectConvexConvex(a, b)
        return float(inter) / min(area_a, area_b)

    def _is_duplicate(self, tr: Track, t: float, D: float) -> bool:
        """Same physical object as one already counted? Checked in belt coordinates."""
        xb = tr.cx - D
        hull = self._belt_hull(tr, D)
        for (tt, rxb, ry, rid, rhull) in self.recent:
            if rid == tr.id:
                continue
            if abs(rxb - xb) < self.dup_x and abs(ry - tr.cy) < self.dup_y:
                return True                       # ID switch of a counted object
            if self._overlap_ratio(hull, rhull) > self.dup_contain:
                return True                       # a fragment of a counted object
        return False

    def _register(self, tr: Track, t: float, D: float):
        self.recent.append((t, tr.cx - D, tr.cy, tr.id, self._belt_hull(tr, D)))
        self.count_times.append(t)

    def update(self, tracks: list[Track], t: float, D: float, belt_v: float) -> list[CountEvent]:
        while self.recent and t - self.recent[0][0] > self.dup_mem_s:
            self.recent.popleft()
        events: list[CountEvent] = []
        for tr in tracks:
            if tr.state != "confirmed" or not tr.matched_this_frame:
                # only observed positions move a track across the line; a coasting
                # (lost) track keeps its side until it is seen again
                continue
            new_side = self._side(tr.cx, tr.side)
            if tr.first_side == 0 and new_side != 0:
                tr.first_side = new_side
            if tr.side == -1 and new_side == 1:
                if tr.counted:
                    pass
                elif self._is_duplicate(tr, t, D):
                    tr.counted = True
                    self.duplicates += 1
                    events.append(self._event("duplicate", tr, t, D, belt_v))
                else:
                    tr.counted = True
                    self.count += 1
                    self.forward += 1
                    self._register(tr, t, D)
                    events.append(self._event("count", tr, t, D, belt_v))
            elif tr.side == 1 and new_side == -1:
                self.backward += 1
                if self.mode == "net" and tr.counted:
                    self.count -= 1
                    tr.counted = False
                    self.recent = deque(r for r in self.recent if r[3] != tr.id)
                    if self.count_times:
                        self.count_times.pop()
                events.append(self._event("reverse", tr, t, D, belt_v))
            tr.side = new_side
        return events

    def on_removed(self, removed: list[Track], t: float, D: float, belt_v: float) -> list[CountEvent]:
        events = []
        for tr in removed:
            # only objects that were riding the belt: a fragment or a hand moving
            # relative to the belt must not be counted as a missed object
            # ... and only if it was last actually seen close to the line (missed while crossing)
            if (tr.hits >= self.fallback_min_hits and not tr.counted and tr.first_side == -1
                    and tr.cx > self.line and tr.status == "riding"
                    and tr.last_seen_cx > self.line - self.fallback_near
                    and not self._is_duplicate(tr, t, D)):
                tr.counted = True
                self.count += 1
                self.forward += 1
                self.fallbacks += 1
                self._register(tr, t, D)
                events.append(self._event("fallback", tr, t, D, belt_v))
        return events

    def throughput_per_min(self, t: float, window_s: float = 60.0) -> float:
        n = sum(1 for ct in self.count_times if t - ct <= window_s)
        span = min(window_s, max(t, 1e-6))
        return n * 60.0 / span
