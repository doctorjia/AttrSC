# attrhc/retrieval/geo_lookup.py
"""Geocoding utility: place name -> (lat, lon) via geopy Nominatim, in-memory cached.

This exists to put doc.geo_embs and sub-goal geo embeddings in the same
GeoEncoder space (8-dim sphere vector).  Pure text embedding is intentionally
NOT used here — the whole point is coordinate-based proximity, not semantic
similarity of the place name string.

Requires: pip install geopy
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


class GeoCoordLookup:
    """Cached (lat, lon) lookup for place names via Nominatim (OpenStreetMap).

    Results are stored in an in-memory dict for the lifetime of the object.
    Network calls are O(unique names); repeated lookups are O(1).
    """

    def __init__(
        self,
        user_agent: str = "attrhc-geo/1.0",
        timeout: float = 5.0,
    ) -> None:
        self.timeout = timeout
        self._cache: dict[str, tuple[float, float] | None] = {}
        try:
            from geopy.geocoders import Nominatim
            from geopy.extra.rate_limiter import RateLimiter
            _geocoder = Nominatim(user_agent=user_agent, timeout=timeout)
            self._geolocator = RateLimiter(_geocoder.geocode, min_delay_seconds=1.0, error_wait_seconds=2.0)
        except ImportError:
            log.warning("geopy not installed; GeoCoordLookup disabled. pip install geopy")
            self._geolocator = None

    def lookup(self, name: str) -> tuple[float, float] | None:
        """Return (lat, lon) for a place name, or None if unavailable."""
        if not name:
            return None
        key = name.strip().lower()
        if key in self._cache:
            return self._cache[key]
        if self._geolocator is None:
            self._cache[key] = None
            return None
        try:
            loc = self._geolocator(name)   # RateLimiter is callable
            result: tuple[float, float] | None = (
                (float(loc.latitude), float(loc.longitude)) if loc else None
            )
        except Exception as exc:
            log.debug("geocoding failed for %r: %s", name, exc)
            result = None
        self._cache[key] = result
        return result

    def encode_batch(self, names: list[str], geo_encoder) -> list[np.ndarray]:
        """Look up coordinates for each name and encode with geo_encoder.

        Names without resolvable coordinates fall back to name-only encoding
        (xyz=[0,0,0], flag=0, name_hash=md5(name)[:4]).
        """
        result: list[np.ndarray] = []
        for name in names:
            coords = self.lookup(name)
            if coords is not None:
                lat, lon = coords
                emb = geo_encoder.encode(lat=lat, lon=lon, name=name)
            else:
                emb = geo_encoder.encode(lat=None, lon=None, name=name)
            result.append(emb)
        return result
