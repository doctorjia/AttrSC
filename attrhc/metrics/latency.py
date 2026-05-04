"""Latency tracker producing P50 / P95 over a stream of events."""

from __future__ import annotations

import statistics
import time
from contextlib import contextmanager


class LatencyTracker:
    def __init__(self) -> None:
        self._values: list[float] = []

    @contextmanager
    def measure(self):
        t0 = time.time()
        try:
            yield
        finally:
            self._values.append((time.time() - t0) * 1000.0)

    def record(self, ms: float) -> None:
        self._values.append(float(ms))

    def __len__(self) -> int:
        return len(self._values)

    def quantiles(self) -> dict[str, float]:
        if not self._values:
            return {"p50": 0.0, "p95": 0.0, "mean": 0.0, "n": 0}
        s = sorted(self._values)
        n = len(s)
        p50 = s[int(0.5 * (n - 1))]
        p95 = s[int(0.95 * (n - 1))]
        return {"p50": p50, "p95": p95, "mean": statistics.fmean(s), "n": n}
