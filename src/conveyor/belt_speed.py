"""Belt speed and belt odometry.

Measurements (in order of trust):
  1. Phase correlation on the textured *speed lane* strip (objects kept off it).
     Sub-pixel, insensitive to global brightness, and gives a confident *zero*
     when the belt stops.
  2. Sparse Lucas-Kanade flow on open belt, away from objects (median of
     along-belt displacements).
  3. Consensus of tracked objects that ride the belt (fed back by the tracker).

They are fused in a Kalman filter on [velocity, acceleration] with outlier
gating. Odometry D(t) (total belt travel in mm) is the integral the tracker uses
to predict where every object is next.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import Calibration


@dataclass
class BeltReading:
    t: float
    dt: float
    v: float               # filtered belt speed, mm/s (0.0 when stopped)
    v_raw: float           # filtered speed before stop clamping
    a: float               # acceleration, mm/s^2
    dd: float              # belt displacement this frame, mm
    D: float               # cumulative odometry, mm
    conf: float            # 0..1
    source: str            # which measurement drove this frame
    stopped: bool
    pc_response: float = 0.0
    lk_points: int = 0


def phase_shift_1d(a: np.ndarray, b: np.ndarray, window: np.ndarray, max_frac: float = 0.25) -> tuple[float, float]:
    """Shift of ``b`` relative to ``a`` along x (b(x) = a(x - dx)), sub-pixel and unbiased.

    1. Cross-power spectrum per row (FFT along x), summed over rows.
    2. Integer shift from the peak of the normalised correlation (phase correlation).
    3. Sub-pixel remainder from a weighted least-squares fit of the residual phase
       slope: a pure translation is a linear phase ramp, so this has none of the
       integer-locking bias of peak-centroid interpolation.
    Returns (dx, response), where response is the normalised correlation peak (0..1).
    """
    n = a.shape[1]
    A = np.fft.rfft(a * window, axis=1)
    B = np.fft.rfft(b * window, axis=1)
    C = (B * np.conj(A)).sum(axis=0)
    mag = np.abs(C)
    Cn = C / (mag + 1e-9)
    corr = np.fft.irfft(Cn, n=n)
    k = int(np.argmax(corr))
    response = float(corr[k])
    x0 = k if k <= n // 2 else k - n
    u = np.arange(len(C))
    C2 = C * np.exp(2j * np.pi * u * x0 / n)          # remove the integer part
    umax = max(4, int(len(C) * max_frac))
    uu = u[1:umax]
    phi = np.angle(C2[1:umax])
    w = mag[1:umax]
    denom = float(np.sum(w * uu * uu))
    r = -n / (2 * np.pi) * float(np.sum(w * uu * phi)) / denom if denom > 0 else 0.0
    if abs(r) > 1.0:                                  # unreliable fit; keep the integer estimate
        r = 0.0
    return x0 + r, response


class BeltKalman:
    """Constant-acceleration filter on x = [v, a]."""

    def __init__(self, acc_std: float, gate_sigma: float):
        self.x = np.zeros(2)
        self.P = np.diag([1e4, 1e5])
        self.q = acc_std
        self.gate2 = gate_sigma ** 2
        self.initialised = False

    def predict(self, dt: float):
        F = np.array([[1.0, dt], [0.0, 1.0]])
        G = np.array([[0.5 * dt], [1.0]])
        Q = (G @ G.T) * (self.q ** 2) * max(dt, 1e-3)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z: float, std: float, force: bool = False) -> bool:
        if not self.initialised:
            self.reset(z, std)
            return True
        R = std ** 2
        y = z - self.x[0]
        S = self.P[0, 0] + R
        if not force and y * y / S > self.gate2:
            return False
        K = self.P[:, 0] / S
        self.x = self.x + K * y
        self.P = self.P - np.outer(K, self.P[0, :])
        return True

    def reset(self, v: float, std: float):
        self.x = np.array([v, 0.0])
        self.P = np.diag([std ** 2, 1e5])
        self.initialised = True


class BeltSpeedEstimator:
    def __init__(self, cfg: dict, calib: Calibration):
        self.cfg = cfg
        self.calib = calib
        self.k = calib.mm_per_px
        self.methods = list(cfg.get("methods", ["phase_corr_lane", "lk_flow", "object_consensus"]))
        pc = cfg.get("phase_corr", {})
        self.pc_min_resp = float(pc.get("min_response", 0.06))
        self.pc_std = float(pc.get("meas_std_mm_s", 6.0))
        self.pc_max_shift = float(pc.get("max_shift_frac", 0.4))
        lk = cfg.get("lk_flow", {})
        self.lk_max_corners = int(lk.get("max_corners", 200))
        self.lk_min_points = int(lk.get("min_points", 15))
        self.lk_std = float(lk.get("meas_std_mm_s", 15.0))
        self.cons_std = float(cfg.get("consensus", {}).get("meas_std_mm_s", 25.0))
        kf = cfg.get("kalman", {})
        self.kf = BeltKalman(float(kf.get("process_acc_std", 400.0)), float(kf.get("gate_sigma", 5.0)))
        self.reset_after = int(kf.get("reset_after_rejects", 4))
        self.v_stop = float(cfg.get("stop_threshold_mm_s", 6.0))
        self.stop_hold = float(cfg.get("stop_hold_s", 0.3))
        self.resume_hold = float(cfg.get("resume_hold_s", 0.2))
        self.low_conf = float(cfg.get("low_conf", 0.25))
        self.odo_conf = float(cfg.get("odometry_direct_conf", 0.6))

        self.lane_rows = calib.lane_rows
        self.belt_rows = calib.belt_rows
        w = calib.rect_size[0]
        lh = self.lane_rows[1] - self.lane_rows[0]
        self.window = np.hanning(w).astype(np.float32)[None, :] if lh >= 4 else None

        self.prev_gray: np.ndarray | None = None
        self.prev_t: float | None = None
        self.prev_boxes: list = []
        self.D = 0.0
        self.stopped = False
        self._below_since: float | None = None
        self._above_since: float | None = None
        self._reject_streak = 0
        self._rejected: list[float] = []
        self._prev_direct: float | None = None
        self._pending_consensus: tuple[float, float] | None = None   # (velocity, std)
        self.last: BeltReading | None = None

    # ------------------------------------------------------------- measurements
    def _phase_corr(self, prev: np.ndarray, curr: np.ndarray, dt: float):
        r0, r1 = self.lane_rows
        if self.window is None or r1 - r0 < 4:
            return None
        a = prev[r0:r1].astype(np.float32)
        b = curr[r0:r1].astype(np.float32)
        a -= a.mean()
        b -= b.mean()
        dx, resp = phase_shift_1d(a, b, self.window)
        w = a.shape[1]
        if resp < self.pc_min_resp or abs(dx) > self.pc_max_shift * w:
            return ("phase_corr", None, 0.0, float(resp))
        conf = float(np.clip((resp - self.pc_min_resp) / 0.25, 0.05, 1.0))
        v = dx * self.k / dt
        return ("phase_corr", v, conf, float(resp))

    def _lk_flow(self, prev: np.ndarray, curr: np.ndarray, dt: float, boxes_prev, boxes_curr):
        r0, r1 = self.belt_rows
        mask = np.zeros_like(prev, dtype=np.uint8)
        mask[r0:r1] = 255
        pad = 4
        for (x1, y1, x2, y2) in list(boxes_prev) + list(boxes_curr):
            cv2.rectangle(mask, (int(x1) - pad, int(y1) - pad), (int(x2) + pad, int(y2) + pad), 0, -1)
        pts = cv2.goodFeaturesToTrack(prev, self.lk_max_corners, 0.01, 6, mask=mask, blockSize=5)
        if pts is None or len(pts) < self.lk_min_points:
            return ("lk_flow", None, 0.0, 0)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, curr, pts, None, winSize=(15, 15), maxLevel=3)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(curr, prev, nxt, None, winSize=(15, 15), maxLevel=3)
        ok = (st.ravel() == 1) & (st2.ravel() == 1)
        fb = np.linalg.norm((back - pts).reshape(-1, 2), axis=1)
        d = (nxt - pts).reshape(-1, 2)
        ok &= (fb < 0.7) & (np.abs(d[:, 1]) < 1.5)
        if ok.sum() < self.lk_min_points:
            return ("lk_flow", None, 0.0, int(ok.sum()))
        dx = d[ok, 0]
        med = float(np.median(dx))
        inliers = float(np.mean(np.abs(dx - med) < 0.5))
        conf = float(np.clip(inliers * min(1.0, ok.sum() / 40.0), 0.0, 1.0))
        if conf < 0.3:
            return ("lk_flow", None, conf, int(ok.sum()))
        return ("lk_flow", med * self.k / dt, conf, int(ok.sum()))

    def feed_consensus(self, displacements_mm: list[float], dt: float):
        """Called by the pipeline after tracking: per-frame displacement of riding objects."""
        if dt > 0 and len(displacements_mm) >= 2:
            v = float(np.median(displacements_mm)) / dt
            spread = float(np.median(np.abs(np.asarray(displacements_mm) - np.median(displacements_mm)))) / dt
            self._pending_consensus = (v, max(self.cons_std, 2 * spread))
        else:
            self._pending_consensus = None

    # ------------------------------------------------------------- main update
    def update(self, gray: np.ndarray, t: float, boxes_px=(), skip_measure: bool = False) -> BeltReading:
        if self.prev_gray is None:
            self.prev_gray, self.prev_t, self.prev_boxes = gray, t, list(boxes_px)
            self.last = BeltReading(t, 0.0, 0.0, 0.0, 0.0, 0.0, self.D, 0.0, "init", False)
            return self.last

        dt = max(t - self.prev_t, 1e-3)
        self.kf.predict(dt)

        meas = []
        resp, lk_n = 0.0, 0
        if not skip_measure:
            if "phase_corr_lane" in self.methods:
                m = self._phase_corr(self.prev_gray, gray, dt)
                if m:
                    resp = m[3]
                    if m[1] is not None:
                        meas.append((m[0], m[1], m[2], self.pc_std / max(m[2], 0.1)))
            if "lk_flow" in self.methods:
                m = self._lk_flow(self.prev_gray, gray, dt, self.prev_boxes, boxes_px)
                lk_n = m[3]
                if m[1] is not None:
                    meas.append((m[0], m[1], m[2], self.lk_std / max(m[2], 0.1)))
        if not meas and "object_consensus" in self.methods and self._pending_consensus and not skip_measure:
            v, std = self._pending_consensus
            meas.append(("consensus", v, 0.35, std))

        source, conf, accepted_v = "predict", 0.0, None
        any_accepted = False
        for name, v, c, std in meas:
            if self.kf.update(v, std):
                any_accepted = True
                if accepted_v is None:
                    source, conf, accepted_v = name, c, v
        if meas and not any_accepted:
            self._reject_streak += 1
            self._rejected.append(meas[0][1])
            self._rejected = self._rejected[-self.reset_after:]
            if self._reject_streak >= self.reset_after:
                # a sustained disagreement is a real speed step (e.g. emergency stop): follow it,
                # but only if the rejected readings agree with each other (not random outliers)
                r = np.asarray(self._rejected)
                med = float(np.median(r))
                if float(np.max(np.abs(r - med))) <= max(30.0, 0.25 * abs(med)):
                    name, _, c, std = meas[0]
                    self.kf.reset(med, std)
                    source, conf, accepted_v = name + "+reset", c, med
                    self._reject_streak = 0
                    self._rejected = []
        else:
            self._reject_streak = 0
            self._rejected = []

        v_f, a_f = float(self.kf.x[0]), float(self.kf.x[1])
        if source == "predict":
            conf = 0.0 if not meas else 0.1

        # stop detection with hysteresis on the filtered speed
        if abs(v_f) < self.v_stop:
            self._above_since = None
            if self._below_since is None:
                self._below_since = t
            if not self.stopped and t - self._below_since >= self.stop_hold:
                self.stopped = True
        else:
            self._below_since = None
            if abs(v_f) > 2 * self.v_stop:
                if self._above_since is None:
                    self._above_since = t
                if self.stopped and t - self._above_since >= self.resume_hold:
                    self.stopped = False
            else:
                self._above_since = None

        # Odometry: a direct, high-confidence displacement measurement is used as is,
        # even when the velocity filter gates it (e.g. the first frames of a sudden
        # restart). Otherwise the accepted measurement, otherwise the filter.
        direct = next((m for m in meas if m[0] != "consensus" and m[2] >= self.odo_conf), None)
        prev_direct, self._prev_direct = self._prev_direct, (direct[1] if direct is not None else None)
        if direct is not None and accepted_v is None:
            # gated by the filter: trust it only if the previous frame said the same thing
            # (a real sudden restart), not for a one-frame outlier
            if prev_direct is None or abs(direct[1] - prev_direct) > max(30.0, 0.3 * abs(direct[1])):
                direct = None
        if direct is not None:
            v_odo = direct[1]
        elif accepted_v is not None and conf >= self.low_conf:
            v_odo = accepted_v
        else:
            v_odo = v_f
        if self.stopped and abs(v_odo) < self.v_stop:
            v_odo = 0.0                     # no drift from sub-threshold noise while stopped
        dd = v_odo * dt
        self.D += dd

        self.prev_gray, self.prev_t, self.prev_boxes = gray, t, list(boxes_px)
        self.last = BeltReading(t, dt, 0.0 if self.stopped else v_f, v_f, a_f, dd, self.D,
                                float(conf), source, self.stopped, resp, lk_n)
        return self.last
