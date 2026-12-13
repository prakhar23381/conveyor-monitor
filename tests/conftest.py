import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyor.calibration import Calibration  # noqa: E402

GEOMETRY = {
    "canvas_length_mm": 1200, "canvas_width_mm": 600, "mm_per_px": 2.0,
    "belt_y_mm": [70, 458], "lane_y_mm": [478, 522], "count_line_x_mm": 650,
    "entry_x_mm": 100, "exit_x_mm": 1100,
}


@pytest.fixture
def calib() -> Calibration:
    """Identity-like calibration: image px == belt mm (so tests can work in mm)."""
    img = [[0, 0], [1200, 0], [1200, 600], [0, 600]]
    return Calibration.from_points(img, img, GEOMETRY, image_size=(1200, 600))


@pytest.fixture
def rng():
    return np.random.default_rng(0)
