"""Tests for the pieces added for real footage: stabiliser, polygon clipping, config
inheritance, the vanishing-point calibration and the perturbation timeline."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from conveyor.config import load_config  # noqa: E402
from conveyor.detect.image_seg import _clip_polygon, _signed_area  # noqa: E402
from conveyor.stabilize import Stabilizer  # noqa: E402


def test_clip_polygon_to_quad():
    quad = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)        # counter-clockwise in y-up terms
    if _signed_area(quad) < 0:
        quad = quad[::-1]
    sq = np.array([[5, 5], [15, 5], [15, 15], [5, 15]], float)
    out = _clip_polygon(sq, quad)
    assert abs(abs(_signed_area(out)) - 25.0) < 1e-6                   # the 5x5 overlap
    inside = np.array([[2, 2], [4, 2], [4, 4], [2, 4]], float)
    assert abs(abs(_signed_area(_clip_polygon(inside, quad))) - 4.0) < 1e-6
    outside = np.array([[20, 20], [30, 20], [30, 30]], float)
    assert len(_clip_polygon(outside, quad)) == 0


def test_stabilizer_undoes_a_camera_shift(rng):
    h, w = 360, 640
    base = (rng.random((h, w)) * 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 2.0)
    ref = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    st = Stabilizer({"enabled": True, "work_width": 640,
                     "static_polygons": [[[0, 0], [w, 0], [w, h], [0, h]]]})
    st.set_reference(ref)
    M = np.float32([[1, 0, 23.0], [0, 1, -14.0]])                      # the camera moved
    moved = cv2.warpAffine(ref, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    aligned = st.align(moved)
    assert st.ok
    c = np.array([[[w / 2, h / 2]]])
    back = cv2.perspectiveTransform(c + np.array([[[23.0, -14.0]]]), st.H)
    assert np.linalg.norm(back - c) < 0.5                               # sub-pixel back onto the reference
    err = np.abs(aligned[60:-60, 60:-60].astype(float) - ref[60:-60, 60:-60].astype(float)).mean()
    assert err < 6.0


def test_config_extends_merges(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("a: 1\nnested:\n  x: 1\n  y: 2\n")
    site = tmp_path / "site.yaml"
    site.write_text("extends: base.yaml\nnested:\n  y: 5\n")
    cfg = load_config(site, ["nested.x=9"])
    assert cfg == {"a": 1, "nested": {"x": 9, "y": 5}}


def test_vanishing_point_calibration_recovers_a_rectangle():
    from calibrate_vp import solve
    f, w, h = 900.0, 1280, 720
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    # a level camera 1.6 m above a belt plane, pitched down 35 deg, yawed 30 deg
    pitch, yaw = np.radians(35), np.radians(30)
    Rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    Ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    R = Rx @ Ry
    cam = np.array([0.0, -1.6, -3.0])

    def proj(X):                       # world: x along belt, y down (plane y=0), z forward
        p = K @ (R @ (np.asarray(X) - cam))
        return p[:2] / p[2]
    L, W = 2.0, 0.8                    # true belt piece: 2.0 m long, 0.8 m wide
    far = [proj([-1.0, 0, 0.4 + W]), proj([1.0, 0, 0.4 + W])]
    near = [proj([-1.0, 0, 0.4]), proj([1.0, 0, 0.4])]
    quad, aspect, v1, v2, nadir = solve(far, near, f, (w, h))
    # the recovered rectangle spans the near edge between the two near points: its length/width
    assert abs(aspect - L / W) / (L / W) < 0.03


def test_perturb_timeline():
    from perturb import parse_ops
    order, rate = parse_ops("play:0-9,slow:10-14:2,hold:14:5,play:15-end", 30)
    assert len(order) == 10 + 10 + 5 + 15
    assert rate[:10] == [1.0] * 10
    assert rate[10:20] == [0.5] * 10 and order[11] == 10.5           # interpolated in-between frame
    assert rate[20:25] == [0.0] * 5 and set(order[20:25]) == {14}
    assert order[-1] == 29
