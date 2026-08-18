"""Numeric encoder: value + unit -> small fixed vector via signed log + unit hash bucket."""

from __future__ import annotations

import hashlib
import math

import numpy as np


class NumericEncoder:
    dim: int = 8  # 4 magnitude features + 4 unit-hash bins

    @staticmethod
    def _signed_log(x: float) -> float:
        return math.copysign(math.log10(abs(x) + 1e-12), x)

    def _unit_hash(self, unit: str | None) -> np.ndarray:
        if not unit:
            return np.zeros(4, dtype=np.float32)
        h = hashlib.md5(unit.lower().encode()).digest()
        return np.array([(b - 128) / 128.0 for b in h[:4]], dtype=np.float32)

    def encode(self, value: float, unit: str | None = None) -> np.ndarray:
        v = float(value)
        sl = self._signed_log(v)
        feats = np.array(
            [
                math.tanh(sl / 10.0),
                math.tanh(v / 1e3),
                math.tanh(v / 1e6),
                math.copysign(1.0, v) if v != 0 else 0.0,
            ],
            dtype=np.float32,
        )
        return np.concatenate([feats, self._unit_hash(unit)])
