from __future__ import annotations

from collections import OrderedDict

import numpy as np

from .base import CacheBaseline


class LRUCache(CacheBaseline):
    name = "lru"

    def __init__(self, capacity: int = 1000) -> None:
        super().__init__(capacity)
        self._d: OrderedDict[str, str] = OrderedDict()

    def lookup(self, query: str, q_emb: np.ndarray) -> str | None:
        if query in self._d:
            self._d.move_to_end(query)
            self.stats.hits += 1
            return self._d[query]
        self.stats.misses += 1
        return None

    def insert(self, query: str, q_emb: np.ndarray, answer: str) -> None:
        if query in self._d:
            self._d.move_to_end(query)
            self._d[query] = answer
            return
        self._d[query] = answer
        self.stats.inserts += 1
        if len(self._d) > self.capacity:
            self._d.popitem(last=False)
            self.stats.evictions += 1
