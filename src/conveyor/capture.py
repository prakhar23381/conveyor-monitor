"""Frame sources with real timestamps.

* Live sources (webcam / RTSP / HTTP) are read on a background thread that keeps
  only the newest frame, so processing never builds a backlog. Every frame is
  stamped with ``time.monotonic()`` at grab time.
* Files are read sequentially and stamped from the frame index and the file's fps
  (optionally paced in real time).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray
    t: float          # seconds (monotonic for live, media time for files)
    index: int        # index of the frame at the source (gaps = dropped frames)


def _parse_source(source):
    if isinstance(source, int):
        return source, True
    s = str(source)
    if s.isdigit():
        return int(s), True
    live = s.startswith(("rtsp://", "http://", "https://", "udp://", "tcp://"))
    return s, live


class FrameSource:
    def __init__(self, source, width: int | None = None, height: int | None = None,
                 fps: float | None = None, realtime: bool = False):
        self.source, self.is_live = _parse_source(source)
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video source {source!r}")
        if self.is_live:
            if width:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps:
                self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or fps or 30.0)
        if self.fps <= 1 or self.fps > 240:
            self.fps = float(fps or 30.0)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if not self.is_live else 0
        self.realtime = realtime
        self._index = -1
        self._t0_wall: float | None = None
        self.dropped = 0

        self._lock = threading.Condition()
        self._latest: Frame | None = None
        self._consumed_index = -1
        self._running = False
        if self.is_live:
            self._running = True
            self._thread = threading.Thread(target=self._reader, daemon=True)
            self._thread.start()

    # ------------------------------------------------------------ live thread
    def _reader(self):
        idx = 0
        while self._running:
            ok, img = self.cap.read()
            t = time.monotonic()
            if not ok:
                with self._lock:
                    self._running = False
                    self._lock.notify_all()
                break
            with self._lock:
                self._latest = Frame(img, t, idx)
                self._lock.notify_all()
            idx += 1

    def read(self) -> Frame | None:
        if self.is_live:
            with self._lock:
                while self._running and (self._latest is None or self._latest.index == self._consumed_index):
                    self._lock.wait(timeout=1.0)
                if self._latest is None or self._latest.index == self._consumed_index:
                    return None
                f = self._latest
                if self._consumed_index >= 0:
                    self.dropped += max(0, f.index - self._consumed_index - 1)
                self._consumed_index = f.index
                return f

        ok, img = self.cap.read()
        if not ok:
            return None
        self._index += 1
        t = self._index / self.fps
        if self.realtime:
            now = time.monotonic()
            if self._t0_wall is None:
                self._t0_wall = now - t
            wait = self._t0_wall + t - now
            if wait > 0:
                time.sleep(wait)
        return Frame(img, t, self._index)

    def release(self):
        self._running = False
        if self.is_live and hasattr(self, "_thread"):
            self._thread.join(timeout=2.0)
        self.cap.release()
