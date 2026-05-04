"""Proximity (k-NN majority) cache: lookup returns the answer of the entry
with highest cosine similarity if above threshold, else miss.

Eviction by reverse-recency (LRU). Keeps most-recently-used entries.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from .base import CacheBaseline


class ProximityCache(CacheBaseline):
    name = "proximity"

    def __init__(self, capacity: int = 1000, threshold: float = 0.8) -> None:
        super().__init__(capacity)
        self.threshold = threshold
        self._d: OrderedDict[str, tuple[np.ndarray, str]] = OrderedDict()

    def lookup(self, query: str, q_emb: np.ndarray) -> str | None:
        if not self._d:
            self.stats.misses += 1
            return None
        keys = list(self._d.keys())
        M = np.stack([self._d[k][0] for k in keys])
        Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
        q = q_emb / (np.linalg.norm(q_emb) + 1e-9)
        sims = Mn @ q
        idx = int(np.argmax(sims))
        if sims[idx] >= self.threshold:
            k = keys[idx]
            self._d.move_to_end(k)
            self.stats.hits += 1
            return self._d[k][1]
        self.stats.misses += 1
        return None

    def insert(self, query: str, q_emb: np.ndarray, answer: str) -> None:
        if query in self._d:
            self._d.move_to_end(query)
            self._d[query] = (np.asarray(q_emb, dtype=np.float32), answer)
            return
        self._d[query] = (np.asarray(q_emb, dtype=np.float32), answer)
        self.stats.inserts += 1
        if len(self._d) > self.capacity:
            self._d.popitem(last=False)
            self.stats.evictions += 1
