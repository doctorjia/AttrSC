"""Semantic cache (GPTCache-style): cosine similarity over query embeddings.

Lookup returns the cached answer if max similarity >= threshold; on miss
new entry is appended; on capacity overflow the oldest entry is evicted.
"""

from __future__ import annotations

import numpy as np

from .base import CacheBaseline


class SemanticCache(CacheBaseline):
    name = "semantic"

    def __init__(self, capacity: int = 1000, threshold: float = 0.85) -> None:
        super().__init__(capacity)
        self.threshold = threshold
        self._embs: list[np.ndarray] = []
        self._answers: list[str] = []
        self._queries: list[str] = []

    def _M(self) -> np.ndarray | None:
        if not self._embs:
            return None
        M = np.stack(self._embs)
        norms = np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
        return M / norms

    def lookup(self, query: str, q_emb: np.ndarray) -> str | None:
        M = self._M()
        if M is None:
            self.stats.misses += 1
            return None
        q = q_emb / (np.linalg.norm(q_emb) + 1e-9)
        sims = M @ q
        idx = int(np.argmax(sims))
        if sims[idx] >= self.threshold:
            self.stats.hits += 1
            return self._answers[idx]
        self.stats.misses += 1
        return None

    def insert(self, query: str, q_emb: np.ndarray, answer: str) -> None:
        self._embs.append(np.asarray(q_emb, dtype=np.float32))
        self._answers.append(answer)
        self._queries.append(query)
        self.stats.inserts += 1
        if len(self._embs) > self.capacity:
            self._embs.pop(0)
            self._answers.pop(0)
            self._queries.pop(0)
            self.stats.evictions += 1
