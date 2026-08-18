"""Time encoder: ISO 8601 interval -> normalised vector.

Representation choices (PDF says "type-safe normalised encoder"):
- 6 dims: [start_unix_norm, end_unix_norm, mid_unix_norm, span_log, year_sin, year_cos]
- All values normalised to [-1, 1] using a fixed reference window (1900..2100).
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np

REF_START = datetime(1900, 1, 1, tzinfo=timezone.utc).timestamp()
REF_END = datetime(2100, 1, 1, tzinfo=timezone.utc).timestamp()
REF_RANGE = REF_END - REF_START


def _parse_iso(s: str | None) -> float | None:
    if s is None:
        return None
    try:
        if len(s) == 4:  # year only
            return datetime(int(s), 1, 1, tzinfo=timezone.utc).timestamp()
        if len(s) == 7:  # year-month
            y, m = s.split("-")
            return datetime(int(y), int(m), 1, tzinfo=timezone.utc).timestamp()
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


class TimeEncoder:
    dim: int = 6

    def encode(self, start: str | None, end: str | None) -> np.ndarray:
        s = _parse_iso(start)
        e = _parse_iso(end) if end else s
        if s is None and e is None:
            return np.zeros(self.dim, dtype=np.float32)
        if s is None:
            s = e
        if e is None:
            e = s
        mid = 0.5 * (s + e)
        span = max(1.0, e - s)
        s_n = 2 * (s - REF_START) / REF_RANGE - 1
        e_n = 2 * (e - REF_START) / REF_RANGE - 1
        m_n = 2 * (mid - REF_START) / REF_RANGE - 1
        span_log = math.log10(span) / 10.0  # ~0..1 for seconds-to-millennia
        year = datetime.fromtimestamp(mid, tz=timezone.utc).year
        ang = 2 * math.pi * year / 200.0
        return np.array([s_n, e_n, m_n, span_log, math.sin(ang), math.cos(ang)], dtype=np.float32)
