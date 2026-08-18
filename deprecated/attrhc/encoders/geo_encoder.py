"""Geo encoder: (lat, lon) -> 3D unit vector + name-hash bucket; supports name-only fallback."""

from __future__ import annotations

import hashlib
import math

import numpy as np


class GeoEncoder:
    dim: int = 8  # 3 (xyz) + 1 (has_coords flag) + 4 (name hash)

    def _name_hash(self, name: str | None) -> np.ndarray:
        if not name:
            return np.zeros(4, dtype=np.float32)
        h = hashlib.md5(name.lower().encode()).digest()
        return np.array([(b - 128) / 128.0 for b in h[:4]], dtype=np.float32)

    def encode(self, lat: float | None = None, lon: float | None = None, name: str | None = None) -> np.ndarray:
        if lat is None or lon is None:
            xyz = np.zeros(3, dtype=np.float32)
            flag = 0.0
        else:
            phi = math.radians(lat)
            theta = math.radians(lon)
            xyz = np.array(
                [math.cos(phi) * math.cos(theta), math.cos(phi) * math.sin(theta), math.sin(phi)],
                dtype=np.float32,
            )
            flag = 1.0
        return np.concatenate([xyz, np.array([flag], dtype=np.float32), self._name_hash(name)])
