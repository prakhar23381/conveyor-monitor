"""YOLO instance-segmentation detector (class-agnostic 'object')."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..calibration import Calibration
from .base import DetectContext, Detection, filter_detections


def _pick_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class YoloDetector:
    def __init__(self, cfg: dict, det_cfg: dict, calib: Calibration):
        from ultralytics import YOLO

        weights = Path(cfg.get("weights", "models/belt_obj_seg.pt"))
        if not weights.exists() and weights.suffix == ".pt" and "/" in str(weights):
            raise FileNotFoundError(
                f"YOLO weights not found at {weights}. Train them with tools/train_yolo.py, "
                "or run with detector.type=classical.")
        self.model = YOLO(str(weights))
        self.imgsz = int(cfg.get("imgsz", 640))
        self.conf = float(cfg.get("conf_low", 0.10))
        self.iou = float(cfg.get("iou", 0.5))
        self.device = _pick_device(cfg.get("device", "auto"))
        self.calib = calib
        self.min_area_mm2 = float(det_cfg.get("min_area_mm2", 600))
        self.max_across = float(det_cfg.get("max_across_frac", 0.92))

    def detect(self, rect_bgr: np.ndarray, ctx: DetectContext | None = None) -> list[Detection]:
        res = self.model.predict(rect_bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                 retina_masks=True, agnostic_nms=True, verbose=False,
                                 device=self.device)[0]
        dets: list[Detection] = []
        if res.boxes is None or len(res.boxes) == 0:
            return dets
        scores = res.boxes.conf.cpu().numpy()
        boxes = res.boxes.xyxy.cpu().numpy()
        polys = res.masks.xy if res.masks is not None else [None] * len(scores)
        for s, b, poly in zip(scores, boxes, polys):
            if poly is not None and len(poly) >= 3:
                d = Detection.from_contour(poly, float(s))
            else:
                x1, y1, x2, y2 = b
                d = Detection.from_contour(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]), float(s))
            if d is not None:
                dets.append(d)
        return filter_detections(dets, self.calib, self.min_area_mm2, self.max_across)
