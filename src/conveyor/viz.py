"""Overlay on the camera view + a side panel with the three live numbers."""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .calibration import Calibration
from .pipeline import FrameResult

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREY, DIM = (240, 240, 240), (150, 150, 150), (90, 90, 90)
STATE_COLOURS = {
    "RUNNING": (90, 200, 90), "ACCELERATING": (80, 200, 200), "DECELERATING": (60, 170, 240),
    "STOPPED": (70, 70, 230), "REVERSING": (220, 120, 220), "DEGRADED": (40, 140, 255),
    "STARTING": (180, 180, 180),
}
STATUS_COLOURS = {"riding": (90, 200, 90), "slipping": (40, 170, 255), "stuck": (60, 60, 240),
                  "pushed": (230, 160, 60)}


def _id_colour(i: int) -> tuple[int, int, int]:
    h = (i * 47) % 180
    hsv = np.uint8([[[h, 200, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def _text(img, s, org, scale=0.5, colour=WHITE, thick=1, outline=True):
    org = (int(org[0]), int(org[1]))
    if outline:                       # dark halo for legibility on video
        cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, colour, thick, cv2.LINE_AA)


def _ptext(img, s, org, scale=0.5, colour=WHITE, thick=1):
    """Panel text: the panel background is already dark, so no halo."""
    _text(img, s, org, scale, colour, thick, outline=False)


class Visualizer:
    def __init__(self, calib: Calibration, panel_width: int = 400, sparkline_s: float = 30.0):
        self.calib = calib
        self.panel_w = panel_width
        self.spark_s = sparkline_s
        self.speed_hist: deque = deque(maxlen=4000)
        self.count_marks: deque = deque(maxlen=500)
        self._fps_t: deque = deque(maxlen=30)

    def _poly(self, pts_mm) -> np.ndarray:
        return np.round(self.calib.mm_to_image(pts_mm)).astype(np.int32)

    def _draw_static(self, img):
        c = self.calib
        L = c.canvas_length_mm
        by0, by1 = c.belt_y_mm
        ly0, ly1 = c.lane_y_mm
        cv2.polylines(img, [self._poly([[0, by0], [L, by0], [L, by1], [0, by1]])], True, DIM, 1, cv2.LINE_AA)
        cv2.polylines(img, [self._poly([[0, ly0], [L, ly0], [L, ly1], [0, ly1]])], True, (200, 200, 0), 1, cv2.LINE_AA)
        lx = c.count_line_x_mm
        p = self._poly([[lx, by0 - 10], [lx, by1 + 10]])
        cv2.line(img, tuple(p[0]), tuple(p[1]), (0, 220, 255), 2, cv2.LINE_AA)
        _text(img, "COUNT LINE", tuple(p[0] + np.array([5, -6])), 0.45, (0, 220, 255))
        for x in (c.entry_x_mm, c.exit_x_mm):
            p = self._poly([[x, by0], [x, by1]])
            cv2.line(img, tuple(p[0]), tuple(p[1]), DIM, 1, cv2.LINE_AA)

    def _draw_tracks(self, img, r: FrameResult):
        for tr in r.tracks:
            if tr.state == "tentative":
                continue
            col = _id_colour(tr.id)
            if tr.state == "lost":
                # coasting on belt odometry, not currently seen: quiet grey outline, no label
                x1, y1, x2, y2 = tr.box
                poly = self._poly([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
                cv2.polylines(img, [poly], True, DIM, 1, cv2.LINE_AA)
                continue
            if tr.contour_mm is not None:
                poly = self._poly(tr.contour_mm)
            else:
                x1, y1, x2, y2 = tr.box
                poly = self._poly([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            cv2.polylines(img, [poly], True, col, 2, cv2.LINE_AA)
            top = poly[np.argmin(poly[:, 1])]
            label = f"#{tr.id} {tr.vx:4.0f} mm/s"
            if tr.status != "riding":
                label += f" {tr.status.upper()}"
            _text(img, label, (int(top[0]) - 30, int(top[1]) - 8), 0.45,
                  STATUS_COLOURS.get(tr.status, col) if tr.status != "riding" else col)
            if tr.counted:
                c = self._poly([[tr.cx, tr.cy]])[0]
                cv2.circle(img, tuple(c), 4, (0, 220, 255), -1, cv2.LINE_AA)

    def _sparkline(self, panel, x0, y0, w, h, t_now):
        cv2.rectangle(panel, (x0, y0), (x0 + w, y0 + h), (45, 45, 45), -1)
        pts = [(t, v) for t, v in self.speed_hist if t_now - t <= self.spark_s]
        vmax = max([abs(v) for _, v in pts] + [100.0]) * 1.15
        zero_y = y0 + h // 2 if any(v < 0 for _, v in pts) else y0 + h - 4
        scale = (zero_y - y0 - 4) / vmax
        cv2.line(panel, (x0, zero_y), (x0 + w, zero_y), DIM, 1)
        for tm in self.count_marks:
            if t_now - tm <= self.spark_s:
                x = int(x0 + w - (t_now - tm) / self.spark_s * w)
                cv2.line(panel, (x, y0 + h - 10), (x, y0 + h), (0, 220, 255), 1)
        if len(pts) >= 2:
            poly = np.array([[int(x0 + w - (t_now - t) / self.spark_s * w), int(zero_y - v * scale)] for t, v in pts],
                            dtype=np.int32)
            cv2.polylines(panel, [poly], False, (90, 200, 90), 2, cv2.LINE_AA)
        _ptext(panel, f"belt speed, last {int(self.spark_s)} s  (ticks = counts)", (x0, y0 - 8), 0.42, GREY)

    def render(self, frame: np.ndarray, r: FrameResult, latency_ms: float | None = None,
               fps: float | None = None, warnings: list[str] | None = None) -> np.ndarray:
        img = frame.copy()
        self._draw_static(img)
        self._draw_tracks(img, r)
        self.speed_hist.append((r.t, r.belt.v))
        for e in r.events:
            if e.kind in ("count", "fallback"):
                self.count_marks.append(e.t)

        H = img.shape[0]
        W = self.panel_w
        panel = np.full((H, W, 3), 28, np.uint8)
        y = 40
        _ptext(panel, "CONVEYOR MONITOR", (16, y), 0.7, WHITE, 2)
        y += 50
        _ptext(panel, "OBJECTS PASSED", (16, y), 0.5, GREY)
        _ptext(panel, f"{r.count}", (16, y + 62), 2.2, WHITE, 4)
        _ptext(panel, f"{r.throughput_per_min:5.1f} / min", (W - 150, y + 58), 0.6, GREY)
        y += 100
        _ptext(panel, "BELT SPEED", (16, y), 0.5, GREY)
        v = r.belt.v
        _ptext(panel, f"{v:6.1f} mm/s", (16, y + 45), 1.2, WHITE, 3)
        _ptext(panel, f"{v * 0.06:5.2f} m/min", (W - 150, y + 42), 0.6, GREY)
        y += 70
        col = STATE_COLOURS.get(r.state, WHITE)
        cv2.rectangle(panel, (16, y), (W - 16, y + 36), col, -1)
        cv2.putText(panel, r.state, (28, y + 26), FONT, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
        y += 56
        _ptext(panel, f"belt confidence {r.belt.conf:4.2f}  ({r.belt.source})", (16, y), 0.45, GREY)
        cv2.rectangle(panel, (16, y + 8), (W - 16, y + 16), (60, 60, 60), -1)
        cv2.rectangle(panel, (16, y + 8), (16 + int((W - 32) * r.belt.conf), y + 16), (90, 200, 90), -1)
        y += 60
        self._sparkline(panel, 16, y, W - 32, 90, r.t)
        y += 120
        _ptext(panel, "RECENT OBJECTS", (16, y), 0.5, GREY)
        y += 8
        for o in reversed(r.recent_objects[-5:]):
            y += 22
            _ptext(panel, f"#{o['id']:<4d} {o['speed']:7.1f} mm/s   {o['status']}", (24, y), 0.48,
                  STATUS_COLOURS.get(o["status"], WHITE))
        yb = H - 70
        live = [tr for tr in r.tracks if tr.state != "tentative"]
        _ptext(panel, f"tracks {len(live)}  dets {len(r.detections)}  gain {r.pre.gain:4.2f}", (16, yb), 0.45, GREY)
        perf = f"proc {r.proc_ms:5.1f} ms"
        if fps:
            perf += f"   {fps:4.1f} FPS"
        if latency_ms is not None:
            perf += f"   lat {latency_ms:4.0f} ms"
        _ptext(panel, perf, (16, yb + 22), 0.45, GREY)
        _ptext(panel, f"t = {r.t:7.2f} s", (16, yb + 44), 0.45, GREY)
        for i, w in enumerate(warnings or []):
            _text(img, w, (16, 30 + 26 * i), 0.7, (40, 140, 255), 2)
        return np.hstack([img, panel])
