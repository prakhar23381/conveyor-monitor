"""Camera-to-belt-plane calibration.

A homography ``H`` maps image pixels to belt-plane millimetres. The rectified
"canvas" is a top-down image of the belt where 1 px = ``mm_per_px`` mm and the
x-axis is the direction of travel. Every downstream module works in that frame,
so perspective from an off-angle CCTV camera is removed once, here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass
class Calibration:
    H: np.ndarray                      # image px -> belt mm (3x3)
    canvas_length_mm: float
    canvas_width_mm: float
    mm_per_px: float
    belt_y_mm: tuple[float, float]
    lane_y_mm: tuple[float, float]
    count_line_x_mm: float
    entry_x_mm: float
    exit_x_mm: float
    image_size: tuple[int, int] | None = None        # (w, h)
    image_points: list | None = None
    world_points: list | None = None
    reprojection_error_mm: float | None = None
    camera_ground_mm: tuple[float, float] | None = None   # belt-plane point below the camera
    M: np.ndarray = field(init=False, repr=False)     # image px -> rect px
    M_inv: np.ndarray = field(init=False, repr=False)
    H_inv: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.H = np.asarray(self.H, dtype=np.float64)
        k = float(self.mm_per_px)
        S = np.array([[1 / k, 0, 0], [0, 1 / k, 0], [0, 0, 1]], dtype=np.float64)
        self.M = S @ self.H
        self.M_inv = np.linalg.inv(self.M)
        self.H_inv = np.linalg.inv(self.H)

    # ---------------------------------------------------------------- geometry
    @property
    def rect_size(self) -> tuple[int, int]:
        """(width, height) of the rectified canvas in pixels."""
        return (int(round(self.canvas_length_mm / self.mm_per_px)),
                int(round(self.canvas_width_mm / self.mm_per_px)))

    def mm_to_px(self, v):
        return np.asarray(v, dtype=np.float64) / self.mm_per_px

    def px_to_mm(self, v):
        return np.asarray(v, dtype=np.float64) * self.mm_per_px

    def rows_px(self, y_range_mm) -> tuple[int, int]:
        h = self.rect_size[1]
        r0 = int(np.clip(np.floor(y_range_mm[0] / self.mm_per_px), 0, h))
        r1 = int(np.clip(np.ceil(y_range_mm[1] / self.mm_per_px), 0, h))
        return r0, r1

    @property
    def belt_rows(self) -> tuple[int, int]:
        return self.rows_px(self.belt_y_mm)

    @property
    def lane_rows(self) -> tuple[int, int]:
        return self.rows_px(self.lane_y_mm)

    def warp(self, frame: np.ndarray, interpolation=cv2.INTER_LINEAR) -> np.ndarray:
        return cv2.warpPerspective(frame, self.M, self.rect_size, flags=interpolation,
                                   borderMode=cv2.BORDER_CONSTANT)

    def mm_to_image(self, pts_mm) -> np.ndarray:
        pts = np.asarray(pts_mm, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H_inv).reshape(-1, 2)

    def image_to_mm(self, pts_img) -> np.ndarray:
        pts = np.asarray(pts_img, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    # ---------------------------------------------------------------- io
    def to_dict(self) -> dict:
        return {
            "H": self.H.tolist(),
            "canvas_length_mm": float(self.canvas_length_mm),
            "canvas_width_mm": float(self.canvas_width_mm),
            "mm_per_px": float(self.mm_per_px),
            "belt_y_mm": [float(v) for v in self.belt_y_mm],
            "lane_y_mm": [float(v) for v in self.lane_y_mm],
            "count_line_x_mm": float(self.count_line_x_mm),
            "entry_x_mm": float(self.entry_x_mm),
            "exit_x_mm": float(self.exit_x_mm),
            "image_size": list(self.image_size) if self.image_size else None,
            "image_points": np.asarray(self.image_points).tolist() if self.image_points is not None else None,
            "world_points": np.asarray(self.world_points).tolist() if self.world_points is not None else None,
            "reprojection_error_mm": self.reprojection_error_mm,
            "camera_ground_mm": list(self.camera_ground_mm) if self.camera_ground_mm is not None else None,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls(
            H=np.array(d["H"]),
            canvas_length_mm=d["canvas_length_mm"], canvas_width_mm=d["canvas_width_mm"],
            mm_per_px=d["mm_per_px"],
            belt_y_mm=tuple(d["belt_y_mm"]), lane_y_mm=tuple(d["lane_y_mm"]),
            count_line_x_mm=d["count_line_x_mm"], entry_x_mm=d["entry_x_mm"], exit_x_mm=d["exit_x_mm"],
            image_size=tuple(d["image_size"]) if d.get("image_size") else None,
            image_points=d.get("image_points"), world_points=d.get("world_points"),
            reprojection_error_mm=d.get("reprojection_error_mm"),
            camera_ground_mm=tuple(d["camera_ground_mm"]) if d.get("camera_ground_mm") else None,
        )

    @classmethod
    def from_points(cls, image_points, world_points, geometry: dict,
                    image_size: tuple[int, int] | None = None) -> "Calibration":
        img = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
        wld = np.asarray(world_points, dtype=np.float64).reshape(-1, 2)
        if len(img) < 4:
            raise ValueError("need at least 4 point correspondences")
        H, _ = cv2.findHomography(img, wld, 0)
        if H is None:
            raise RuntimeError("homography estimation failed (points collinear?)")
        proj = cv2.perspectiveTransform(img.reshape(-1, 1, 2), H).reshape(-1, 2)
        err = float(np.sqrt(np.mean(np.sum((proj - wld) ** 2, axis=1))))
        g = geometry
        return cls(
            H=H,
            canvas_length_mm=g["canvas_length_mm"], canvas_width_mm=g["canvas_width_mm"],
            mm_per_px=g["mm_per_px"],
            belt_y_mm=tuple(g["belt_y_mm"]), lane_y_mm=tuple(g["lane_y_mm"]),
            count_line_x_mm=g["count_line_x_mm"], entry_x_mm=g["entry_x_mm"], exit_x_mm=g["exit_x_mm"],
            image_size=image_size, image_points=img.tolist(), world_points=wld.tolist(),
            reprojection_error_mm=err,
            camera_ground_mm=(tuple(g["camera_ground_point_mm"])
                              if isinstance(g.get("camera_ground_point_mm"), (list, tuple)) else None),
        )

    def with_geometry(self, geometry: dict) -> "Calibration":
        """Same homography, new regions (e.g. after editing config.yaml)."""
        return Calibration(
            H=self.H, canvas_length_mm=geometry["canvas_length_mm"],
            canvas_width_mm=geometry["canvas_width_mm"], mm_per_px=geometry["mm_per_px"],
            belt_y_mm=tuple(geometry["belt_y_mm"]), lane_y_mm=tuple(geometry["lane_y_mm"]),
            count_line_x_mm=geometry["count_line_x_mm"], entry_x_mm=geometry["entry_x_mm"],
            exit_x_mm=geometry["exit_x_mm"], image_size=self.image_size,
            image_points=self.image_points, world_points=self.world_points,
            reprojection_error_mm=self.reprojection_error_mm,
            camera_ground_mm=(tuple(geometry["camera_ground_point_mm"])
                              if isinstance(geometry.get("camera_ground_point_mm"), (list, tuple))
                              else self.camera_ground_mm),
        )


# -------------------------------------------------------------------- ArUco
def _aruco_detector(dictionary: str):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(d, params)


def detect_aruco_centres(frame: np.ndarray, dictionary: str = "DICT_4X4_50") -> dict[int, np.ndarray]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    corners, ids, _ = _aruco_detector(dictionary).detectMarkers(gray)
    out: dict[int, np.ndarray] = {}
    if ids is None:
        return out
    for c, i in zip(corners, ids.flatten()):
        out[int(i)] = c.reshape(4, 2).mean(axis=0)
    return out


def calibrate_from_aruco(frame: np.ndarray, marker_world: dict, geometry: dict,
                         dictionary: str = "DICT_4X4_50") -> Calibration:
    found = detect_aruco_centres(frame, dictionary)
    ids = [int(i) for i in marker_world if int(i) in found]
    if len(ids) < 4:
        raise RuntimeError(f"found ArUco markers {sorted(found)}; need 4 of {sorted(int(i) for i in marker_world)}")
    img = [found[i] for i in ids]
    wld = [marker_world[i] if i in marker_world else marker_world[str(i)] for i in ids]
    h, w = frame.shape[:2]
    return Calibration.from_points(img, wld, geometry, image_size=(w, h))


class DriftMonitor:
    """Re-detects the fixed ArUco markers now and then; warns if the camera moved."""

    def __init__(self, calib: Calibration, marker_world: dict, dictionary: str,
                 every_s: float = 5.0, warn_px: float = 4.0):
        self.calib = calib
        self.marker_world = {int(k): v for k, v in (marker_world or {}).items()}
        self.dictionary = dictionary
        self.every_s = every_s
        self.warn_px = warn_px
        self._last_t = -1e9
        self.last_drift_px: float | None = None

    def check(self, frame: np.ndarray, t: float) -> float | None:
        if not self.marker_world or t - self._last_t < self.every_s:
            return None
        self._last_t = t
        found = detect_aruco_centres(frame, self.dictionary)
        drifts = []
        for i, w in self.marker_world.items():
            if i in found:
                expected = self.calib.mm_to_image([w])[0]
                drifts.append(float(np.linalg.norm(found[i] - expected)))
        if not drifts:
            return None
        self.last_drift_px = max(drifts)
        return self.last_drift_px

    @property
    def drifted(self) -> bool:
        return self.last_drift_px is not None and self.last_drift_px > self.warn_px
