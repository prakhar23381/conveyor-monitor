"""Run outputs: JSONL event log, per-frame CSV time series, JSON summary."""
from __future__ import annotations

import csv
import json
from pathlib import Path

TIMESERIES_FIELDS = ["frame", "t", "belt_mm_s", "belt_raw_mm_s", "belt_acc", "belt_conf", "belt_source",
                     "odometry_mm", "state", "count", "n_tracks", "n_dets", "gain", "light_jump",
                     "proc_ms", "latency_ms"]


def _clean(v):
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            return None
        return round(v, 4)
    return v


class RunLogger:
    def __init__(self, out_dir: str | Path):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._events = open(self.dir / "events.jsonl", "w")
        self._ts_f = open(self.dir / "timeseries.csv", "w", newline="")
        self._ts = csv.DictWriter(self._ts_f, fieldnames=TIMESERIES_FIELDS, extrasaction="ignore")
        self._ts.writeheader()

    def event(self, d: dict):
        self._events.write(json.dumps({k: _clean(v) for k, v in d.items()}) + "\n")
        self._events.flush()

    def row(self, d: dict):
        self._ts.writerow({k: _clean(v) for k, v in d.items()})

    def summary(self, d: dict):
        with open(self.dir / "summary.json", "w") as f:
            json.dump(d, f, indent=2, default=lambda o: _clean(float(o)) if hasattr(o, "__float__") else str(o))

    def close(self):
        self._events.close()
        self._ts_f.close()
