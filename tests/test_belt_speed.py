"""Belt speed: sub-pixel accuracy, sign, confident zero, stop/restart hysteresis, odometry."""
import cv2
import numpy as np
import pytest

from conveyor.belt_speed import BeltSpeedEstimator, phase_shift_1d


def _texture(rng, h=300, w=4000):
    return cv2.GaussianBlur((rng.random((h, w)) * 255).astype(np.float32), (0, 0), 1.2)


def _frame(tex, offset_px, width=600):
    """Rectified frame whose belt content is shifted right by ``offset_px``."""
    M = np.float32([[1, 0, offset_px], [0, 1, 0]])
    return cv2.warpAffine(tex, M, (tex.shape[1], tex.shape[0]), flags=cv2.INTER_CUBIC)[:, 1500:1500 + width]


@pytest.mark.parametrize("shift", [0.0, 0.25, 1.5, 3.33, 5.75, -2.6])
def test_phase_shift_subpixel_and_sign(rng, shift):
    tex = _texture(rng, h=22)
    a = _frame(tex, 0.0)
    b = _frame(tex, shift)
    win = np.hanning(a.shape[1]).astype(np.float32)[None, :]
    dx, resp = phase_shift_1d(a - a.mean(), b - b.mean(), win)
    assert dx == pytest.approx(shift, abs=0.06)
    assert resp > 0.3


def test_estimator_speed_odometry_and_stop(rng, calib):
    tex = _texture(rng)
    est = BeltSpeedEstimator({"methods": ["phase_corr_lane"]}, calib)
    fps, k = 30.0, calib.mm_per_px
    profile = [200.0] * 60 + [0.0] * 30 + [150.0] * 60          # mm/s per frame
    pos_px, t = 0.0, 0.0
    readings = []
    for v in profile:
        pos_px += v / fps / k
        t += 1 / fps
        readings.append(est.update(_frame(tex, pos_px).astype(np.uint8), t))
    running = [r.v for r in readings[20:58]]
    assert np.median(running) == pytest.approx(200.0, rel=0.01)
    stopped = readings[75:88]
    assert all(r.stopped and r.v == 0.0 for r in stopped)          # confident zero
    assert readings[-1].v == pytest.approx(150.0, rel=0.02)
    assert not readings[-1].stopped
    true_D = sum(profile[1:]) / fps
    assert readings[-1].D == pytest.approx(true_D, rel=0.01)


def test_brightness_change_does_not_create_motion(rng, calib):
    tex = _texture(rng)
    est = BeltSpeedEstimator({"methods": ["phase_corr_lane"]}, calib)
    for i in range(20):
        gain = 1.0 if i < 10 else 0.5                               # light switched off
        f = np.clip(_frame(tex, 0.0) * gain, 0, 255).astype(np.uint8)
        r = est.update(f, i / 30)
    assert abs(r.v_raw) < 2.0
