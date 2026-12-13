"""Instance segmentation on the *camera* image, mapped onto the belt plane.

The other detectors run on the rectified top-down canvas. That is right for a
camera that looks down at the belt, but from a low, oblique CCTV angle a tall
box is smeared across the canvas by the rectification and looks nothing like
its training data. Here the model sees the camera image as is. Each mask is
clipped to the belt-plane region of the image (so the top of a tall object,
which is not on the belt plane, is cut away) and its outline is mapped to
canvas pixels with the calibration homography. The tracker and counter then
work exactly as with the other detectors.

Models:
  * ``yoloe-11s-seg-pf.pt``: prompt-free open-vocabulary segmentation. Works on
    unseen object types with no training; every class except the excluded
    ones (people, hands) is treated as "object".
  * any ultralytics ``*-seg.pt`` fine-tuned on the user's own belt.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..calibration import Calibration
from ..config import REPO_ROOT
from .base import DetectContext, Detection, filter_detections
from .yolo import _pick_device

DEFAULT_EXCLUDE = ("person", "man", "woman", "boy", "girl", "child", "hand", "arm", "leg", "foot", "shoe",
                   "sneaker", "boot", "sock", "jeans", "trousers", "pants", "shorts", "sweatpants", "glove",
                   "floor", "carpet", "wall", "ceiling", "conveyor", "escalator", "showcase", "dashboard",
                   "countertop", "workbench", "table", "shelf", "rack", "cage", "fence", "radiator",
                   "storage room", "glass floor", "window",
                   # scene / surface categories of the prompt-free vocabulary
                   "room", "office", "store", "shop", "desk", "door", "cabinet", "shelve", "vending machine",
                   "heater", "picture", "frame", "chair", "floor", "belt", "machine", "factory", "warehouse",
                   "rink", "court", "field", "road", "runway", "platform", "sidewalk", "pavement", "stage",
                   "ground", "parking lot", "hallway", "corridor", "aisle", "bed", "ice", "gym", "lobby", "terminal",
                   "station", "airport", "glass")


class ImageSegDetector:
    def __init__(self, cfg: dict, det_cfg: dict, calib: Calibration):
        from ultralytics import YOLO, YOLOE

        w = str(cfg.get("weights", "yoloe-11s-seg-pf.pt"))
        if not Path(w).exists() and not w.startswith("yoloe") and (REPO_ROOT / w).exists():
            w = str(REPO_ROOT / w)
        self.model = YOLOE(w) if "yoloe" in Path(w).name else YOLO(w)
        self.names = self.model.names
        self.imgsz = int(cfg.get("imgsz", 640))
        self.conf = float(cfg.get("conf", 0.15))
        self.iou = float(cfg.get("iou", 0.6))
        self.device = _pick_device(cfg.get("device", "auto"))
        excl = cfg.get("exclude_names", DEFAULT_EXCLUDE)
        self.exclude = {i for i, n in self.names.items() if any(n.lower() == e or n.lower().endswith(" " + e) for e in excl)}
        self.max_canvas_frac = float(cfg.get("max_canvas_frac", 0.45))
        # From a low camera, the part of a tall object above the belt plane is smeared away from
        # the camera by the rectification. Keep only this depth behind the ground-contact edge.
        self.footprint_depth_mm = cfg.get("footprint_depth_mm", 450)
        self.part_frac = float(cfg.get("part_containment", 0.7))
        self.group_cover = float(cfg.get("group_cover", 0.6))
        # masks whose mean colour is the belt's own colour are belt surface, not objects
        self.belt_delta_e = float(cfg.get("belt_colour_delta_e", 14.0))
        self.belt_max_std = float(cfg.get("belt_max_l_std", 22.0))
        self.calib = calib
        self.min_area_mm2 = float(det_cfg.get("min_area_mm2", 600))
        self.max_across = float(det_cfg.get("max_across_frac", 0.92))
        self._plane_mask = None
        self.last_raw = []          # (image-space polygon, score, name) for the overlay

    def _quad(self):
        if self._plane_mask is None:
            c = self.calib
            L, W = c.canvas_length_mm, c.canvas_width_mm
            q = c.mm_to_image([[0, 0], [L, 0], [L, W], [0, W]])
            # counter-clockwise order for clipping
            if _signed_area(q) < 0:
                q = q[::-1]
            self._plane_mask = q
        return self._plane_mask

    def _truncate(self, rp: np.ndarray) -> np.ndarray:
        k = self.calib.mm_per_px
        g = np.asarray(self.calib.camera_ground_mm, np.float64) / k
        c = rp.mean(axis=0)
        u = c - g
        u /= (np.linalg.norm(u) + 1e-9)                    # away from the camera
        proj = (rp - g) @ u
        near = proj.min()
        lim = near + self.footprint_depth_mm / k
        if proj.max() <= lim:
            return rp
        # half-plane (p - g).u <= lim as a big counter-clockwise box
        n = np.array([-u[1], u[0]])
        R = 1e5
        p0 = g + u * lim
        hp = np.array([p0 + n * R, p0 - n * R, p0 - n * R - u * R, p0 + n * R - u * R])
        if _signed_area(hp) < 0:
            hp = hp[::-1]
        return _clip_polygon(rp, hp)

    def detect(self, rect_bgr: np.ndarray, ctx: DetectContext | None = None) -> list[Detection]:
        frame = ctx.frame if ctx is not None and ctx.frame is not None else None
        if frame is None:
            raise RuntimeError("image_seg detector needs the camera frame (DetectContext.frame)")
        res = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou, retina_masks=False,
                                 agnostic_nms=True, verbose=False, device=self.device)[0]
        self.last_raw = []
        if res.boxes is None or len(res.boxes) == 0 or res.masks is None:
            return []
        quad = self._quad()
        rw, rh = self.calib.rect_size
        small_shape = (frame.shape[0] // 4 + 1, frame.shape[1] // 4 + 1)
        lab = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        r0, r1 = self.calib.lane_rows
        belt_ref = np.median(lab[r0:r1].reshape(-1, 3), axis=0)
        canvas_area = float(rw * rh)
        scores = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        cand = []
        for poly, s, k in zip(res.masks.xy, scores, clss):
            if k in self.exclude or poly is None or len(poly) < 3:
                continue
            clipped = _clip_polygon(np.asarray(poly, np.float64), quad)
            if len(clipped) < 3 or abs(_signed_area(clipped)) < 50:
                continue
            rp = cv2.perspectiveTransform(clipped.reshape(-1, 1, 2), self.calib.M).reshape(-1, 2)
            if self.footprint_depth_mm and self.calib.camera_ground_mm is not None:
                rp = self._truncate(rp)
                if len(rp) < 3:
                    continue
            rm = np.zeros((rh, rw), np.uint8)
            cv2.fillPoly(rm, [np.round(rp).astype(np.int32)], 1)
            a = float(cv2.countNonZero(rm))
            if a < 1 or a > self.max_canvas_frac * canvas_area:
                continue
            if self.belt_delta_e > 0:
                px = lab[rm > 0]
                mean = px.mean(axis=0)
                # belt-coloured AND as plain as the belt (a black-and-white parcel averages to grey)
                if np.linalg.norm(mean - belt_ref) < self.belt_delta_e and px[:, 0].std() < self.belt_max_std:
                    continue
            # nesting is judged on the camera-image masks: neighbouring tall objects overlap in the
            # rectified view (both are smeared away from the camera) but not in the image
            im = np.zeros(small_shape, np.uint8)
            cv2.fillPoly(im, [np.round(np.asarray(poly) * 0.25).astype(np.int32)], 1)
            ia = float(max(cv2.countNonZero(im), 1))
            cand.append([rm > 0, a, float(s), self.names.get(k, str(k)), np.asarray(poly), im > 0, ia])
        # nested masks: drop parts of an object, and drop "group" masks that are a union of objects
        keep = [True] * len(cand)
        order = sorted(range(len(cand)), key=lambda i: -cand[i][6])
        for i in order:
            if not keep[i]:
                continue
            inside = []
            for j in order:
                if j == i or not keep[j] or cand[j][6] >= cand[i][6]:
                    continue
                inter = float(np.count_nonzero(cand[i][5] & cand[j][5]))
                if inter / cand[j][6] >= self.part_frac:
                    inside.append(j)
            big_parts = [j for j in inside if cand[j][6] >= 0.10 * cand[i][6]]
            if len(big_parts) >= 2:
                keep[i] = False                # contains two real objects: a group or a surface region
                continue
            if len(inside) >= 2:
                union = np.zeros_like(cand[i][5])
                for j in inside:
                    union |= cand[j][5]
                if np.count_nonzero(union & cand[i][5]) / cand[i][6] >= self.group_cover:
                    keep[i] = False            # a group: keep the members
                    continue
            for j in inside:
                keep[j] = False                # parts (labels, tape) of this object
        dets, raws = [], []
        for c, k in zip(cand, keep):
            if not k:
                continue
            rm = c[0].astype(np.uint8)
            cnts, _ = cv2.findContours(rm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            d = Detection.from_contour(cnt.reshape(-1, 2), c[2])
            if d is not None:
                dets.append(d)
                raws.append((c[4], c[2], c[3]))
        kept = filter_detections(dets, self.calib, self.min_area_mm2, self.max_across)
        ids = {id(d) for d in kept}
        self.last_raw = [r for d, r in zip(dets, raws) if id(d) in ids]   # image-space outlines of the kept objects
        return kept


def _signed_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _clip_polygon(poly: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman: clip any polygon to a convex polygon (counter-clockwise)."""
    out = poly
    n = len(quad)
    for i in range(n):
        a, b = quad[i], quad[(i + 1) % n]
        if len(out) == 0:
            break
        e = b - a
        side = e[0] * (out[:, 1] - a[1]) - e[1] * (out[:, 0] - a[0])     # >= 0: inside (left of edge)
        nxt = []
        m = len(out)
        for j in range(m):
            p, q = out[j], out[(j + 1) % m]
            sp, sq = side[j], side[(j + 1) % m]
            if sp >= 0:
                nxt.append(p)
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                nxt.append(p + t * (q - p))
        out = np.array(nxt) if nxt else np.zeros((0, 2))
    return out
