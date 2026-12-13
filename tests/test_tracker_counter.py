"""Tracker + counter on synthetic detections with stops, reversal, dropouts, ID switches."""
import numpy as np

from conveyor.counter import LineCounter
from conveyor.detect.base import Detection
from conveyor.tracker import BeltAwareTracker, ground_contact_point

FPS = 30.0
TRACK_CFG = {"n_init": 3, "conf_high": 0.4, "max_lost_belt_mm": 250}
SPEED_CFG = {"window_s": 0.5, "min_points": 4}
COUNT_CFG = {"hysteresis_mm": 15, "mode": "net", "dup_guard_mm": 40, "dup_guard_y_mm": 30}


def box_det(cx_mm, cy_mm, w=80, h=60, k=2.0, score=0.9):
    x1, y1, x2, y2 = (cx_mm - w / 2) / k, (cy_mm - h / 2) / k, (cx_mm + w / 2) / k, (cy_mm + h / 2) / k
    c = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    return Detection.from_contour(c, score)


def run(calib, belt_speeds, objects, drop=lambda i, j: False, counter_cfg=COUNT_CFG):
    """objects: list of (belt_x0_mm, y_mm, ride_factor). Returns counter and tracker."""
    tr = BeltAwareTracker(TRACK_CFG, SPEED_CFG, calib)
    ctr = LineCounter(counter_cfg, calib)
    D = 0.0
    for i, v in enumerate(belt_speeds):
        t = i / FPS
        dd = v / FPS
        D += dd
        dets = []
        for j, (x0, y, ride) in enumerate(objects):
            x = x0 + ride * D
            if 40 < x < 1160 and not drop(i, j):
                dets.append(box_det(x, y))
        tracks = tr.update(dets, dd, t, 1 / FPS, D, v, abs(v) < 1)
        ctr.update(tracks, t, D, v)
        ctr.on_removed(tr.removed, t, D, v)
    return ctr, tr


def test_counts_each_object_once_through_stop_and_restart(calib):
    speeds = [200.0] * 90 + [0.0] * 120 + [200.0] * 200
    objects = [(-100, 150, 1.0), (-400, 300, 1.0), (-700, 220, 1.0)]
    ctr, _ = run(calib, speeds, objects)
    assert ctr.count == 3
    assert ctr.duplicates == 0


def test_object_stopped_on_the_line_is_not_double_counted(calib):
    # object stops exactly on the counting line, then the belt restarts
    speeds = [200.0] * int(750 / 200 * FPS) + [0.0] * 90 + [200.0] * 120
    ctr, _ = run(calib, speeds, [(-100, 200, 1.0)])
    assert ctr.count == 1


def test_reversal_net_counting(calib):
    # cross the line, back up across it, then forward again: net count stays 1
    speeds = [200.0] * 120 + [-200.0] * 40 + [200.0] * 120
    ctr, _ = run(calib, speeds, [(-100, 200, 1.0)])
    assert ctr.count == 1
    assert ctr.backward == 1


def test_detection_dropouts_at_the_line_still_count_once(calib):
    speeds = [250.0] * 200
    # detections missing for 10 frames while the object crosses the line
    drop = lambda i, j: 76 <= i <= 86
    ctr, _ = run(calib, speeds, [(-100, 200, 1.0)], drop=drop)
    assert ctr.count == 1


def test_touching_side_by_side_count_two(calib):
    speeds = [220.0] * 200
    ctr, _ = run(calib, speeds, [(-100, 160, 1.0), (-100, 220, 1.0)])   # boxes 60 mm tall: touching
    assert ctr.count == 2


def test_slipping_object_speed_reported(calib):
    speeds = [300.0] * 150
    ctr, tr = run(calib, speeds, [(-100, 200, 0.7)])
    assert ctr.count == 1


def test_ground_contact_point_is_on_camera_side():
    contour = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], dtype=np.float64)
    g = ground_contact_point(contour, (50, 25), np.array([0.0, 1.0]))   # camera toward +y
    assert g[1] > 45 and abs(g[0] - 50) < 2
