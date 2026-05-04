"""FIFO + diversity dropout: keep entries spread across embedding space.

On insert overflow, evict the entry whose nearest-neighbor cosine similarity
to others is highest (i.e. the most redundant point).
"""

from __future__ import annotations

import numpy as np

from .base import CacheBaseline


class DiverseFIFOCache(CacheBaseline):
    name = "fifo_div"

    def __init__(self, capacity: int = 1000, threshold: float = 0.85) -> None:
        super().__init__(capacity)
        self.threshold = threshold
        self._embs: list[np.ndarray] = []
        self._answers: list[str] = []

    def _matrix(self) -> np.ndarray:
        if not self._embs:
            return np.zeros((0, 1), dtype=np.float32)
        M = np.stack(self._embs)
        return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)

    def lookup(self, query: str, q_emb: np.ndarray) -> str | None:
        if not self._embs:
            self.stats.misses += 1
            return None
        Mn = self._matrix()
        q = q_emb / (np.linalg.norm(q_emb) + 1e-9)
        sims = Mn @ q
        idx = int(np.argmax(sims))
        if sims[idx] >= self.threshold:
            self.stats.hits += 1
            return self._answers[idx]
        self.stats.misses += 1
        return None

    def insert(self, query: str, q_emb: np.ndarray, answer: str) -> None:
        self._embs.append(np.asarray(q_emb, dtype=np.float32))
        self._answers.append(answer)
        self.stats.inserts += 1
        if len(self._embs) <= self.capacity:
            return
        Mn = self._matrix()
        S = Mn @ Mn.T
        np.fill_diagonal(S, -1.0)
        max_sim = S.max(axis=1)
        victim = int(np.argmax(max_sim))
        self._embs.pop(victim)
        self._answers.pop(victim)
        self.stats.evictions += 1
