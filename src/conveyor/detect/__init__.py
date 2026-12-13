from .base import DetectContext, Detection, Detector


def make_detector(det_cfg: dict, calib):
    kind = det_cfg.get("type", "classical")
    if kind == "classical":
        from .classical import ClassicalDetector
        return ClassicalDetector(det_cfg.get("classical", {}), det_cfg, calib)
    if kind == "yolo":
        from .yolo import YoloDetector
        return YoloDetector(det_cfg.get("yolo", {}), det_cfg, calib)
    if kind == "image_seg":
        from .image_seg import ImageSegDetector
        return ImageSegDetector(det_cfg.get("image_seg", {}), det_cfg, calib)
    raise ValueError(f"unknown detector type {kind!r}")


__all__ = ["DetectContext", "Detection", "Detector", "make_detector"]
