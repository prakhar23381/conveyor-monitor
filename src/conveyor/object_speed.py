"""Per-object speed from a track's timestamped positions."""
from __future__ import annotations

import numpy as np


def theil_sen(t: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Median of pairwise slopes: robust to outlier positions (bad masks, merges)."""
    t = np.asarray(t, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    n = len(t)
    if n < 2:
        return 0.0, float(x[0]) if n else 0.0
    i, j = np.triu_indices(n, 1)
    dt = t[j] - t[i]
    ok = dt > 1e-6
    if not ok.any():
        return 0.0, float(np.median(x))
    slope = float(np.median((x[j] - x[i])[ok] / dt[ok]))
    intercept = float(np.median(x - slope * t))
    return slope, intercept


def robust_velocity(samples, window_s: float, min_points: int = 4) -> tuple[float, float, float, int]:
    """Velocity over the last ``window_s`` seconds.

    ``samples`` is a sequence of (t, x, y). Returns (vx, vy, stderr_vx, n_points).
    """
    if len(samples) < 2:
        return 0.0, 0.0, float("inf"), len(samples)
    arr = np.asarray(samples, dtype=np.float64)
    t_end = arr[-1, 0]
    arr = arr[arr[:, 0] >= t_end - window_s]
    if len(arr) < min_points:
        return 0.0, 0.0, float("inf"), len(arr)
    if len(arr) > 40:                       # bound the O(n^2) cost
        arr = arr[np.linspace(0, len(arr) - 1, 40).astype(int)]
    t, x, y = arr[:, 0], arr[:, 1], arr[:, 2]
    vx, bx = theil_sen(t, x)
    vy, _ = theil_sen(t, y)
    res = x - (vx * t + bx)
    s = 1.4826 * float(np.median(np.abs(res - np.median(res))))
    sxx = float(np.sum((t - t.mean()) ** 2))
    se = s / np.sqrt(sxx) if sxx > 0 else float("inf")
    return vx, vy, se, len(arr)


def mean_speed(samples, edge: int = 3) -> float:
    """Net displacement / elapsed time over the whole trajectory (median of the ends)."""
    if len(samples) < 2:
        return 0.0
    arr = np.asarray(samples, dtype=np.float64)
    e = max(1, min(edge, len(arr) // 3))
    t0, x0 = np.median(arr[:e, 0]), np.median(arr[:e, 1])
    t1, x1 = np.median(arr[-e:, 0]), np.median(arr[-e:, 1])
    return float((x1 - x0) / (t1 - t0)) if t1 - t0 > 1e-6 else 0.0


def classify_status(v_obj: float, v_belt: float, belt_stopped: bool, slip_abs: float, slip_ratio: float) -> str:
    """riding / slipping / stuck / pushed relative to the belt."""
    diff = v_obj - v_belt
    thr = max(slip_abs, slip_ratio * abs(v_belt))
    if abs(diff) <= thr:
        return "riding"
    if not belt_stopped and abs(v_obj) < slip_abs and abs(v_belt) > 2 * slip_abs:
        return "stuck"
    if np.sign(diff) == np.sign(v_belt if v_belt != 0 else v_obj) and abs(v_obj) > abs(v_belt):
        return "pushed"
    return "slipping"
