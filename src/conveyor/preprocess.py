"""Photometric normalisation of the rectified belt image.

Global gain normalisation keeps the belt at a constant brightness so a light being
switched on or off does not look like a change in the scene. A sudden brightness
jump is flagged, so downstream estimators can skip that frame's measurement.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import Calibration


@dataclass
class Preprocessed:
    bgr: np.ndarray           # normalised rectified image (uint8)
    gray: np.ndarray          # grayscale of the above
    raw_brightness: float     # median belt brightness before normalisation
    gain: float
    jump: bool                # sudden global brightness change this frame


class Preprocessor:
    def __init__(self, cfg: dict, calib: Calibration):
        self.enabled = bool(cfg.get("gain_normalise", True))
        self.ref_frames = int(cfg.get("gain_ref_frames", 15))
        self.gain_lo, self.gain_hi = cfg.get("gain_limits", [0.4, 3.0])
        self.jump_thr = float(cfg.get("jump_threshold", 0.15))
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if cfg.get("clahe") else None
        r0, _ = calib.belt_rows
        _, r1 = calib.lane_rows
        self.rows = (min(r0, calib.lane_rows[0]), max(r1, calib.belt_rows[1]))
        self._ref_samples: list[float] = []
        self.ref: float | None = None
        self._prev_b: float | None = None

    def process(self, rect_bgr: np.ndarray) -> Preprocessed:
        gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
        r0, r1 = self.rows
        # subsample for speed; the median is robust to objects covering < half the belt
        b = float(np.median(gray[r0:r1:2, ::2])) + 1e-3
        jump = self._prev_b is not None and abs(np.log(b / self._prev_b)) > self.jump_thr
        self._prev_b = b

        gain = 1.0
        out = rect_bgr
        if self.enabled:
            if self.ref is None:
                self._ref_samples.append(b)
                if len(self._ref_samples) >= self.ref_frames:
                    self.ref = float(np.median(self._ref_samples))
            if self.ref is not None:
                gain = float(np.clip(self.ref / b, self.gain_lo, self.gain_hi))
                if abs(gain - 1.0) > 0.01:
                    out = cv2.convertScaleAbs(rect_bgr, alpha=gain)
                    gray = cv2.convertScaleAbs(gray, alpha=gain)
        if self.clahe is not None:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            lab[..., 0] = self.clahe.apply(lab[..., 0])
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        return Preprocessed(out, gray, b, gain, bool(jump))
