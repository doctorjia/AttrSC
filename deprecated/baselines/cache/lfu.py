from __future__ import annotations

from collections import Counter

import numpy as np

from .base import CacheBaseline


class LFUCache(CacheBaseline):
    name = "lfu"

    def __init__(self, capacity: int = 1000) -> None:
        super().__init__(capacity)
        self._d: dict[str, str] = {}
        self._freq: Counter[str] = Counter()

    def lookup(self, query: str, q_emb: np.ndarray) -> str | None:
        if query in self._d:
            self._freq[query] += 1
            self.stats.hits += 1
            return self._d[query]
        self.stats.misses += 1
        return None

    def insert(self, query: str, q_emb: np.ndarray, answer: str) -> None:
        if query in self._d:
            self._d[query] = answer
            self._freq[query] += 1
            return
        if len(self._d) >= self.capacity:
            victim = min(self._freq, key=self._freq.get)
            self._d.pop(victim, None)
            self._freq.pop(victim, None)
            self.stats.evictions += 1
        self._d[query] = answer
        self._freq[query] = 1
        self.stats.inserts += 1
