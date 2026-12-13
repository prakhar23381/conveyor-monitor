"""The per-frame pipeline: rectify -> normalise -> detect -> belt speed -> track -> count."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .belt_speed import BeltReading, BeltSpeedEstimator
from .calibration import Calibration, DriftMonitor
from .config import section
from .counter import CountEvent, LineCounter
from .detect import DetectContext, Detection, make_detector
from .preprocess import Preprocessed, Preprocessor
from .profiler import Profiler
from .stabilize import Stabilizer
from .state_machine import LineStateMachine
from .tracker import BeltAwareTracker, Track


@dataclass
class FrameResult:
    t: float
    rect: np.ndarray
    pre: Preprocessed
    detections: list[Detection]
    belt: BeltReading
    tracks: list[Track]
    events: list[CountEvent]
    state: str
    state_changed: bool
    count: int
    throughput_per_min: float
    proc_ms: float
    drift_px: float | None = None
    frame: np.ndarray | None = None      # stabilised camera frame
    stab_ok: bool = True
    stab_shift_px: float = 0.0
    recent_objects: list = field(default_factory=list)


class Pipeline:
    def __init__(self, cfg: dict, calib: Calibration):
        self.cfg = cfg
        self.calib = calib
        self.stab = Stabilizer(section(cfg, "stabilize"), calib)
        self.pre = Preprocessor(section(cfg, "preprocess"), calib)
        self.detector = make_detector(section(cfg, "detector"), calib)
        self.belt = BeltSpeedEstimator(section(cfg, "belt_speed"), calib)
        self.tracker = BeltAwareTracker(section(cfg, "tracker"), section(cfg, "object_speed"), calib)
        self.counter = LineCounter(section(cfg, "counter"), calib)
        self.state = LineStateMachine(section(cfg, "state"))
        ar = section(cfg, "aruco")
        self.drift = DriftMonitor(calib, ar.get("markers", {}), ar.get("dictionary", "DICT_4X4_50"),
                                  ar.get("drift_check_every_s", 5.0), ar.get("drift_warn_px", 4.0))
        self.prof = Profiler()
        self.recent_objects: list[dict] = []

    def process(self, frame: np.ndarray, t: float) -> FrameResult:
        t0 = time.perf_counter()
        prof = self.prof
        with prof.stage("stabilize"):
            frame = self.stab.align(frame)
        with prof.stage("rectify"):
            rect = self.calib.warp(frame)
            pre = self.pre.process(rect)
        prev_stopped = self.belt.stopped
        with prof.stage("detect"):
            dets = self.detector.detect(pre.bgr, DetectContext(belt_stopped=prev_stopped, lighting_jump=pre.jump, frame=frame))
        with prof.stage("belt"):
            boxes = [d.box_px for d in dets]
            belt = self.belt.update(pre.gray, t, boxes, skip_measure=pre.jump)
        with prof.stage("track"):
            tracks = self.tracker.update(dets, belt.dd, t, belt.dt, belt.D, belt.v, belt.stopped)
            self.belt.feed_consensus(self.tracker.consensus_dx, belt.dt)
            events = self.counter.update(tracks, t, belt.D, belt.v)
            events += self.counter.on_removed(self.tracker.removed, t, belt.D, belt.v)
        state, changed = self.state.update(t, belt.v, belt.a, belt.conf, belt.stopped)
        drift = self.drift.check(frame, t)
        for e in events:
            if e.kind in ("count", "fallback"):
                self.recent_objects.append({"id": e.track_id, "t": e.t, "speed": e.speed_live_mm_s,
                                            "status": e.status, "slip": e.slip_mm_s})
                self.recent_objects = self.recent_objects[-8:]
        proc_ms = (time.perf_counter() - t0) * 1000.0
        return FrameResult(t, rect, pre, dets, belt, tracks, events, state, changed,
                           self.counter.count, self.counter.throughput_per_min(t), proc_ms, drift,
                           recent_objects=list(self.recent_objects), frame=frame,
                           stab_ok=self.stab.ok, stab_shift_px=self.stab.shift_px)
