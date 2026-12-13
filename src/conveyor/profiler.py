"""Per-stage timing (exponential moving average, milliseconds)."""
from __future__ import annotations

import time
from contextlib import contextmanager


class Profiler:
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.ms: dict[str, float] = {}
        self.last: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = (time.perf_counter() - t0) * 1000.0
            self.last[name] = dt
            prev = self.ms.get(name)
            self.ms[name] = dt if prev is None else prev + self.alpha * (dt - prev)

    def summary(self) -> str:
        return "  ".join(f"{k}:{v:.1f}ms" for k, v in self.ms.items())
