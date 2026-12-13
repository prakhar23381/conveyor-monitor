"""Classical object segmentation against a model of the belt's appearance.

Why not ordinary background subtraction? The belt moves, and objects stand still
when the belt stops, so a background model would absorb them. Instead:

* A per-pixel Lab model of the *belt* (blurred, so fine moving texture averages
  out) is learned only from pixels classified as belt, and is frozen while the
  belt is stopped.
* A pixel is foreground if its chroma differs (a/b z-score), if it is clearly
  brighter, or if it is much darker than a shadow would make it. Shadows reduce
  L but keep chroma, so they are not foreground.
* Touching objects are split by cutting along internal edges and running a
  watershed seeded by h-maxima of the distance transform (one seed per "dome").
"""
from __future__ import annotations

import cv2
import numpy as np

from ..calibration import Calibration
from .base import DetectContext, Detection, filter_detections


def _h_maxima_markers(dist: np.ndarray, h: float) -> tuple[int, np.ndarray]:
    """Regional maxima with dynamic >= h (morphological reconstruction by dilation)."""
    marker = np.maximum(dist - h, 0).astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(500):
        nxt = np.minimum(cv2.dilate(marker, kernel), dist)
        if np.array_equal(nxt, marker):
            break
        marker = nxt
    peaks = ((dist - marker) >= h - 1e-3) & (dist > 0)
    n, labels = cv2.connectedComponents(peaks.astype(np.uint8), connectivity=8)
    return n - 1, labels


class ClassicalDetector:
    def __init__(self, cfg: dict, det_cfg: dict, calib: Calibration):
        self.c = cfg
        self.calib = calib
        self.rows = calib.belt_rows
        self.blur = int(cfg.get("blur", 5)) | 1
        self.t_chroma = float(cfg.get("chroma_thresh", 5.0))
        self.t_bright = float(cfg.get("bright_thresh", 4.5))
        self.t_dark = float(cfg.get("dark_thresh", 4.5))
        self.shadow_ratio = float(cfg.get("shadow_ratio", 0.35))
        self.floor_l = float(cfg.get("sigma_floor_l", 5.0))
        self.floor_ab = float(cfg.get("sigma_floor_ab", 2.5))
        self.lr = float(cfg.get("learn_rate", 0.03))
        self.freeze_when_stopped = bool(cfg.get("freeze_when_stopped", True))
        self.split = bool(cfg.get("split_touching", True))
        self.h = float(cfg.get("h_maxima_px", 2.5))
        self.edge_cut = bool(cfg.get("edge_cut", True))
        self.chroma_merge = float(cfg.get("chroma_merge", 0.035))
        self.min_area_mm2 = float(det_cfg.get("min_area_mm2", 600))
        self.max_across = float(det_cfg.get("max_across_frac", 0.92))
        self.mu: np.ndarray | None = None
        self.var: np.ndarray | None = None
        self.last_fg: np.ndarray | None = None

    # ---------------------------------------------------------------- model
    def _init_model(self, lab: np.ndarray):
        # row-wise median is robust to objects present in the first frame
        med = np.median(lab, axis=1, keepdims=True)
        self.mu = np.repeat(med, lab.shape[1], axis=1).astype(np.float32)
        mad = np.median(np.abs(lab - med), axis=1, keepdims=True) * 1.4826
        self.var = np.repeat(mad ** 2, lab.shape[1], axis=1).astype(np.float32)

    def _update_model(self, lab: np.ndarray, belt_mask: np.ndarray, rate: float):
        m = belt_mask[..., None].astype(np.float32) * rate
        diff = lab - self.mu
        self.mu += m * diff
        self.var += m * (diff * diff - self.var)

    # ---------------------------------------------------------------- detect
    def foreground(self, roi_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(cv2.GaussianBlur(roi_bgr, (self.blur, self.blur), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        if self.mu is None or self.mu.shape != lab.shape:
            self._init_model(lab)
        sd = np.sqrt(self.var)
        sl = np.maximum(sd[..., 0], self.floor_l)
        sa = np.maximum(sd[..., 1], self.floor_ab)
        sb = np.maximum(sd[..., 2], self.floor_ab)
        dl = lab[..., 0] - self.mu[..., 0]
        zc = np.sqrt(((lab[..., 1] - self.mu[..., 1]) / sa) ** 2 + ((lab[..., 2] - self.mu[..., 2]) / sb) ** 2)
        zl = dl / sl
        ratio = (lab[..., 0] + 1.0) / (self.mu[..., 0] + 1.0)
        fg = (zc > self.t_chroma) | (zl > self.t_bright) | ((zl < -self.t_dark) & (ratio < self.shadow_ratio))
        fg = fg.astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        # fill holes (e.g. a label on a box that happens to match the belt colour)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(fg)
        cv2.drawContours(filled, cnts, -1, 1, -1)
        self._lab = lab
        return filled

    def learn(self, fg: np.ndarray, ctx: DetectContext):
        if self.freeze_when_stopped and ctx.belt_stopped and not ctx.lighting_jump:
            return
        belt = cv2.dilate(fg, np.ones((9, 9), np.uint8)) == 0
        rate = 0.3 if ctx.lighting_jump else self.lr
        self._update_model(self._lab, belt, rate)

    @staticmethod
    def _grow(comp: np.ndarray, seeds: np.ndarray, n: int, relief: np.ndarray) -> list[np.ndarray]:
        """Watershed-grow ``n`` labelled seeds (1..n) to fill ``comp``."""
        markers = seeds.astype(np.int32) + 1
        markers[seeds == 0] = 0
        markers[comp == 0] = 1
        cv2.watershed(cv2.cvtColor(relief, cv2.COLOR_GRAY2BGR), markers)
        parts = []
        for lbl in range(2, n + 2):
            part = ((markers == lbl) & (comp > 0)).astype(np.uint8)
            if part.any():
                parts.append(part)
        return parts

    def _merge_by_chroma(self, parts: list[np.ndarray], bgr: np.ndarray) -> list[np.ndarray]:
        """Merge adjacent parts of the same chromaticity.

        The faces of one 3D object (top lit, side in shade) and a tape stripe differ
        in brightness but not in normalised colour (r,g,b)/(r+g+b), which is
        invariant to intensity. Two different objects usually differ in it.
        """
        if len(parts) < 2:
            return parts
        means = []
        for p in parts:
            m = bgr[p > 0].astype(np.float64).mean(axis=0)
            means.append(m / max(m.sum(), 1e-6))
        dil = [cv2.dilate(p, np.ones((3, 3), np.uint8)) for p in parts]
        parent = list(range(len(parts)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                if (dil[i] & parts[j]).any() and np.linalg.norm(means[i] - means[j]) < self.chroma_merge:
                    parent[find(j)] = find(i)
        groups: dict[int, np.ndarray] = {}
        for i, p in enumerate(parts):
            r = find(i)
            groups[r] = p if r not in groups else (groups[r] | p)
        return list(groups.values())

    def _split(self, comp: np.ndarray, gray: np.ndarray, bgr: np.ndarray) -> list[np.ndarray]:
        """Split one connected component (uint8 0/1 crop) into object masks.

        1. Edge cut: internal edges split the blob into regions; regions of the
           same hue are merged back (top and side faces of one box, a tape
           stripe), so only boundaries between *different-coloured* objects remain.
        2. Otherwise, geometric split: one watershed seed per distance-transform
           dome (h-maxima), which separates touching objects joined by a neck.
        """
        min_part = max(30, int(self.min_area_mm2 / self.calib.mm_per_px ** 2 * 0.5))
        dist_full = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
        relief = cv2.normalize(-dist_full, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        if self.edge_cut:
            # cut along every edge (outer ones only shrink the blob a little; the
            # watershed regrows the regions to the full mask afterwards)
            edges = cv2.Canny(gray, 30, 90)
            cut = cv2.dilate((edges > 0).astype(np.uint8) & comp, np.ones((3, 3), np.uint8))
            n, lbl, stats, _ = cv2.connectedComponentsWithStats(comp & (1 - cut), connectivity=4)
            big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_part]
            if len(big) >= 2:
                seeds = np.zeros_like(lbl)
                for k, i in enumerate(big, 1):
                    seeds[lbl == i] = k
                parts = self._merge_by_chroma(self._grow(comp, seeds, len(big), relief), bgr)
                if len(parts) >= 2:
                    return [p for p in parts if p.sum() >= min_part] or [comp]
        n, peaks = _h_maxima_markers(dist_full, self.h)
        if n <= 1:
            return [comp]
        parts = [p for p in self._grow(comp, peaks, n, relief) if p.sum() >= min_part]
        return parts if len(parts) >= 2 else [comp]

    def detect(self, rect_bgr: np.ndarray, ctx: DetectContext | None = None) -> list[Detection]:
        ctx = ctx or DetectContext()
        r0, r1 = self.rows
        roi = rect_bgr[r0:r1]
        fg = self.foreground(roi)
        self.last_fg = fg
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        dets: list[Detection] = []
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        k2 = self.calib.mm_per_px ** 2
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area * k2 < self.min_area_mm2:
                continue
            pad = 2
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(fg.shape[1], x + w + pad), min(fg.shape[0], y + h + pad)
            comp = (labels[y0:y1, x0:x1] == i).astype(np.uint8)
            parts = self._split(comp, gray[y0:y1, x0:x1], roi[y0:y1, x0:x1]) if self.split else [comp]
            for p in parts:
                cnts, _ = cv2.findContours(p, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts:
                    continue
                c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
                c += (x0, y0 + r0)
                # score: solidity, so ragged noise blobs rank below compact objects
                hull_area = cv2.contourArea(cv2.convexHull(c)) + 1e-6
                score = float(np.clip(cv2.contourArea(c) / hull_area, 0.0, 1.0))
                d = Detection.from_contour(c, score)
                if d is not None:
                    dets.append(d)
        self.learn(fg, ctx)
        return filter_detections(dets, self.calib, self.min_area_mm2, self.max_across)
