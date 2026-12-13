"""Camera-shake compensation.

CCTV cameras on a conveyor frame vibrate, and a handheld test clip drifts by
tens of pixels. The belt homography is calibrated on one reference frame, so
every new frame is registered back onto that reference before rectification.

Method: corners are picked once on the *static* part of the reference frame
(everything outside the belt and the objects riding on it). For each new frame
they are tracked with pyramidal Lucas-Kanade straight from the reference,
starting from where the previous homography puts them. That way there is no
drift from chaining frame to frame, and large shifts stay inside the LK search
range. A RANSAC homography (current -> reference) warps the frame back.
"""
from __future__ import annotations

import cv2
import numpy as np


class Stabilizer:
    def __init__(self, cfg: dict, calib=None):
        self.enabled = bool(cfg.get("enabled", False))
        self.work_width = int(cfg.get("work_width", 640))
        self.max_corners = int(cfg.get("max_corners", 800))
        self.min_inliers = int(cfg.get("min_inliers", 20))
        self.ransac_px = float(cfg.get("ransac_px", 2.5))
        self.win = int(cfg.get("lk_win", 31))
        self.prev_gray = None          # last frame that aligned, with its H, for the chained fallback
        self.prev_H = None
        self.chained = 0
        self.static_polys = cfg.get("static_polygons")      # image px polygons of the reference frame
        self.belt_margin_mm = float(cfg.get("belt_exclude_margin_mm", 0.0))
        self.exclude_above_px = float(cfg.get("exclude_above_belt_px", 250))
        self.calib = calib
        self.ref_gray = None
        self.ref_pts = None
        self.H = np.eye(3)             # current (full-res) -> reference (full-res)
        self.scale = 1.0
        self.inliers = 0
        self.ok = True
        self.shift_px = 0.0
        ref = cfg.get("reference_image")
        if self.enabled and ref:
            import pathlib
            from .config import REPO_ROOT
            rp = pathlib.Path(ref)
            rp = rp if rp.is_absolute() or rp.exists() else REPO_ROOT / rp
            img = cv2.imread(str(rp))
            if img is None:
                raise FileNotFoundError(f"stabilize.reference_image {ref} not found")
            self.set_reference(img)

    # ----------------------------------------------------------------- setup
    def _static_mask(self, shape) -> np.ndarray:
        h, w = shape
        s = self.scale
        if self.static_polys:
            mask = np.zeros((h, w), np.uint8)
            for poly in self.static_polys:
                cv2.fillPoly(mask, [np.round(np.asarray(poly, np.float64) * s).astype(np.int32)], 255)
            return mask
        mask = np.full((h, w), 255, np.uint8)
        if self.calib is not None:
            c = self.calib
            L, W = c.canvas_length_mm, c.canvas_width_mm
            quad = c.mm_to_image([[0, 0], [L, 0], [L, W], [0, W]]) * s
            q = np.round(quad).astype(np.int32)
            cv2.fillPoly(mask, [q], 0)
            # objects stick up above the belt plane: also drop a band above it
            up = q.copy()
            up[:, 1] -= int(self.exclude_above_px * s)
            cv2.fillPoly(mask, [np.vstack([q, up[::-1]])], 0)
            hull = cv2.convexHull(np.vstack([q, up]))
            cv2.fillPoly(mask, [hull], 0)
        return mask

    def _gray(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

    def set_reference(self, frame: np.ndarray):
        self.scale = min(1.0, self.work_width / frame.shape[1])
        g = self._gray(frame)
        self.ref_gray = g
        mask = self._static_mask(g.shape)
        pts = cv2.goodFeaturesToTrack(g, self.max_corners, 0.005, 5, mask=mask, blockSize=7)
        self.ref_pts = pts.reshape(-1, 2).astype(np.float32) if pts is not None else np.zeros((0, 2), np.float32)
        self.H = np.eye(3)

    def _chain(self, g, S):
        """Fallback: register to the last aligned frame (small motion) and compose."""
        mask = self._static_mask(g.shape)
        # the static mask is defined in reference coordinates: warp it into the previous frame
        Hs_prev = S @ self.prev_H @ np.linalg.inv(S)
        m_prev = cv2.warpPerspective(mask, np.linalg.inv(Hs_prev), (g.shape[1], g.shape[0]), flags=cv2.INTER_NEAREST)
        p0 = cv2.goodFeaturesToTrack(self.prev_gray, self.max_corners, 0.005, 5, mask=m_prev, blockSize=7)
        if p0 is None or len(p0) < self.min_inliers:
            return None
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, g, p0, None, winSize=(self.win, self.win), maxLevel=3)
        ok = st.reshape(-1) == 1
        if ok.sum() < self.min_inliers:
            return None
        Hpc, inl = cv2.findHomography(p1[ok].reshape(-1, 2), p0[ok].reshape(-1, 2), cv2.RANSAC, self.ransac_px)
        if Hpc is None or inl is None or int(inl.sum()) < self.min_inliers:
            return None
        # current -> previous (work scale) -> reference
        return self.prev_H @ np.linalg.inv(S) @ Hpc @ S

    # ----------------------------------------------------------------- per frame
    def align(self, frame: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return frame
        if self.ref_gray is None:
            self.set_reference(frame)
            return frame
        if len(self.ref_pts) < self.min_inliers:
            self.ok = False
            return frame
        g = self._gray(frame)
        s = self.scale
        S = np.diag([s, s, 1.0])
        Hs = S @ self.H @ np.linalg.inv(S)                 # current -> ref, work scale
        guess = cv2.perspectiveTransform(self.ref_pts.reshape(-1, 1, 2), np.linalg.inv(Hs)).reshape(-1, 2)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.ref_gray, g, self.ref_pts.copy(), guess.astype(np.float32).copy(),
                                              winSize=(self.win, self.win), maxLevel=4,
                                              flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        good = st.reshape(-1) == 1
        if good.sum() >= self.min_inliers:
            back, st2, _ = cv2.calcOpticalFlowPyrLK(g, self.ref_gray, nxt[good].copy(), self.ref_pts[good].copy(),
                                                    winSize=(self.win, self.win), maxLevel=4,
                                                    flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            fb = np.linalg.norm(back - self.ref_pts[good], axis=1)
            idx = np.flatnonzero(good)[(st2.reshape(-1) == 1) & (fb < 1.0)]
        else:
            idx = np.zeros(0, int)
        if len(idx) >= self.min_inliers:
            Hn, inl = cv2.findHomography(nxt[idx], self.ref_pts[idx], cv2.RANSAC, self.ransac_px)
            n_in = int(inl.sum()) if inl is not None else 0
            if Hn is not None and n_in >= self.min_inliers:
                self.H = np.linalg.inv(S) @ Hn @ S
                self.inliers = n_in
                self.ok = True
            else:
                self.ok = False
        else:
            self.ok = False
        if self.ok:
            self.prev_gray, self.prev_H, self.chained = g, self.H.copy(), 0
        elif self.prev_gray is not None and self.chained < 60:
            Hc = self._chain(g, S)
            if Hc is not None:
                self.H = Hc
                self.ok = True
                self.chained += 1
                self.prev_gray, self.prev_H = g, Hc.copy()
        h, w = frame.shape[:2]
        c = np.array([[w / 2, h / 2]], np.float64).reshape(-1, 1, 2)
        self.shift_px = float(np.linalg.norm(cv2.perspectiveTransform(c, self.H).reshape(2) - c.reshape(2)))
        return cv2.warpPerspective(frame, self.H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
