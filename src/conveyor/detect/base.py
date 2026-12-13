"""Detector interface. All detectors work on the rectified (top-down) belt image."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np


@dataclass
class Detection:
    box_px: tuple[float, float, float, float]   # x1, y1, x2, y2 in rectified px
    centroid_px: tuple[float, float]
    area_px: float
    score: float
    contour_px: np.ndarray | None = field(default=None, repr=False)   # (N, 2) float

    @classmethod
    def from_contour(cls, contour: np.ndarray, score: float) -> "Detection | None":
        c = np.asarray(contour, dtype=np.float32).reshape(-1, 2)
        if len(c) < 3:
            return None
        m = cv2.moments(c)
        if m["m00"] <= 1e-6:
            return None
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        x1, y1 = c.min(axis=0)
        x2, y2 = c.max(axis=0)
        return cls((float(x1), float(y1), float(x2), float(y2)), (float(cx), float(cy)),
                   float(m["m00"]), float(score), c)


@dataclass
class DetectContext:
    belt_stopped: bool = False
    lighting_jump: bool = False
    frame: np.ndarray | None = None      # stabilised camera frame (for image-space detectors)


class Detector(Protocol):
    def detect(self, rect_bgr: np.ndarray, ctx: DetectContext) -> list[Detection]: ...


def filter_detections(dets: list[Detection], calib, min_area_mm2: float, max_across_frac: float) -> list[Detection]:
    """Shape sanity checks shared by all detectors."""
    k = calib.mm_per_px
    min_area_px = min_area_mm2 / (k * k)
    belt_h_px = (calib.belt_y_mm[1] - calib.belt_y_mm[0]) / k
    y_lo, y_hi = calib.mm_to_px(calib.belt_y_mm)
    out = []
    for d in dets:
        if d.area_px < min_area_px:
            continue
        x1, y1, x2, y2 = d.box_px
        if (y2 - y1) > max_across_frac * belt_h_px:      # full-width stripe: belt seam, not an object
            continue
        if not (y_lo <= d.centroid_px[1] <= y_hi):
            continue
        out.append(d)
    return out
