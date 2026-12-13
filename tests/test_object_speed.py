import numpy as np
import pytest

from conveyor.object_speed import classify_status, mean_speed, robust_velocity, theil_sen


def test_theil_sen_ignores_outliers(rng):
    t = np.linspace(0, 1, 30)
    x = 250.0 * t + 10 + rng.normal(0, 0.5, t.size)
    x[[5, 17, 22]] += [40, -60, 35]                 # bad masks
    slope, _ = theil_sen(t, x)
    assert slope == pytest.approx(250.0, rel=0.02)


def test_robust_velocity_irregular_timestamps(rng):
    t = np.cumsum(rng.uniform(0.02, 0.06, 40))       # jittery / dropped frames
    samples = [(ti, 180.0 * ti + rng.normal(0, 0.4), 50.0) for ti in t]
    vx, vy, se, n = robust_velocity(samples, window_s=0.5)
    assert vx == pytest.approx(180.0, rel=0.02)
    assert abs(vy) < 2
    assert n >= 4 and se < 10


def test_mean_speed_with_stop():
    # 2 s at 200 mm/s, 2 s stopped: net displacement / time = 100 mm/s
    t = np.linspace(0, 4, 121)
    x = np.where(t < 2, 200 * t, 400.0)
    assert mean_speed(list(zip(t, x, np.zeros_like(t)))) == pytest.approx(100.0, rel=0.03)


def test_classify_status():
    assert classify_status(200, 205, False, 20, 0.1) == "riding"
    assert classify_status(150, 250, False, 20, 0.1) == "slipping"
    assert classify_status(2, 250, False, 20, 0.1) == "stuck"
    assert classify_status(350, 250, False, 20, 0.1) == "pushed"
    assert classify_status(0, 0, True, 20, 0.1) == "riding"
