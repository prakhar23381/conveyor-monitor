"""Line state: RUNNING / ACCELERATING / DECELERATING / STOPPED / REVERSING / DEGRADED."""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

RUNNING, ACCEL, DECEL, STOPPED, REVERSING, DEGRADED, STARTING = (
    "RUNNING", "ACCELERATING", "DECELERATING", "STOPPED", "REVERSING", "DEGRADED", "STARTING")


class LineStateMachine:
    def __init__(self, cfg: dict):
        self.v_run = float(cfg.get("run_threshold_mm_s", 12))
        self.a_th = float(cfg.get("accel_threshold_mm_s2", 60))
        self.hold = float(cfg.get("hold_s", 0.3))
        self.deg_conf = float(cfg.get("degraded_conf", 0.2))
        self.deg_hold = float(cfg.get("degraded_hold_s", 1.0))
        self.a_window = float(cfg.get("accel_window_s", 0.5))
        self.state = STARTING
        self._differs_since: float | None = None
        self._low_conf_since: float | None = None
        self._last_t: float | None = None
        self._vhist: deque = deque()
        self.accel = 0.0
        self.time_in = defaultdict(float)
        self.stops: list[list[float]] = []       # [t_start, t_end or None]

    def _smoothed_accel(self, t: float, v: float) -> float:
        """Slope of a least-squares line through the last ``a_window`` seconds of speed."""
        self._vhist.append((t, v))
        while self._vhist and t - self._vhist[0][0] > self.a_window:
            self._vhist.popleft()
        if len(self._vhist) < 4:
            return 0.0
        arr = np.asarray(self._vhist)
        tt = arr[:, 0] - arr[:, 0].mean()
        denom = float((tt ** 2).sum())
        return float((tt * (arr[:, 1] - arr[:, 1].mean())).sum() / denom) if denom > 0 else 0.0

    def _target(self, t, v, a, conf, stopped) -> str:
        if conf < self.deg_conf:
            if self._low_conf_since is None:
                self._low_conf_since = t
            if t - self._low_conf_since >= self.deg_hold:
                return DEGRADED
        else:
            self._low_conf_since = None
        if stopped:
            return STOPPED
        if v < -self.v_run:
            return REVERSING
        if abs(v) < self.v_run:
            return STOPPED
        sa = a * (1 if v >= 0 else -1)
        if sa > self.a_th:
            return ACCEL
        if sa < -self.a_th:
            return DECEL
        return RUNNING

    def update(self, t: float, v: float, a: float, conf: float, stopped: bool) -> tuple[str, bool]:
        """``a`` from the caller is ignored in favour of a smoothed estimate (kept for API symmetry)."""
        if self._last_t is not None:
            self.time_in[self.state] += t - self._last_t
        self._last_t = t
        self.accel = self._smoothed_accel(t, v)
        target = self._target(t, v, self.accel, conf, stopped)
        if target == self.state:
            self._differs_since = None
            return self.state, False
        if self._differs_since is None:
            self._differs_since = t
        immediate = (target in (STOPPED, DEGRADED) or self.state in (STARTING, STOPPED, DEGRADED))
        if not immediate and t - self._differs_since < self.hold:
            return self.state, False
        if self.state == STOPPED and self.stops and self.stops[-1][1] is None:
            self.stops[-1][1] = t
        if target == STOPPED:
            self.stops.append([t, None])
        self.state = target
        self._differs_since = None
        return self.state, True
