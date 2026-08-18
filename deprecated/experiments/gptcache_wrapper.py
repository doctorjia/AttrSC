"""GPTCache-compatible semantic cache for controlled motivation experiments.

Uses GPTCache's official Onnx embedding model (768d, same as GPTCache default)
with cosine similarity matching. Provides a clean experiment interface:
insert/lookup/best_match/reset with FIFO capacity eviction and hit statistics.

Key methods:
  insert(query, answer)                          → add entry to cache
  lookup(query) → (answer, cosine) | None        → check cache at threshold
  best_match(query) → (answer, cosine, q) | None → best hit regardless of threshold
  reset()                                        → clear all entries and stats
"""
from __future__ import annotations

import numpy as np


class GPTCacheWrapper:
    """Semantic cache backed by GPTCache's Onnx embedding (768d, cosine similarity)."""

    def __init__(self, capacity: int = 500, threshold: float = 0.85) -> None:
        from gptcache.embedding import Onnx  # lazy import: model downloads on first call
        self._onnx = Onnx()
        self.capacity = capacity
        self.threshold = threshold
        self._embs: list[np.ndarray] = []    # unit-normalized embeddings
        self._answers: list[str] = []
        self._queries: list[str] = []
        self.hits = 0
        self.misses = 0
        self.inserts = 0

    def _encode(self, query: str) -> np.ndarray:
        emb = np.asarray(self._onnx.to_embeddings(query), dtype=np.float32)
        norm = np.linalg.norm(emb)
        return emb / (norm + 1e-9)

    def insert(self, query: str, answer: str) -> None:
        """Insert a Q→A pair. Evicts the oldest entry when capacity is exceeded."""
        self._embs.append(self._encode(query))
        self._answers.append(answer)
        self._queries.append(query)
        self.inserts += 1
        if len(self._embs) > self.capacity:
            self._embs.pop(0)
            self._answers.pop(0)
            self._queries.pop(0)

    def lookup(self, query: str) -> tuple[str, float] | None:
        """Return (cached_answer, cosine_score) if best cosine ≥ threshold, else None."""
        if not self._embs:
            self.misses += 1
            return None
        q_emb = self._encode(query)
        M = np.stack(self._embs)
        sims = M @ q_emb
        idx = int(np.argmax(sims))
        score = float(sims[idx])
        if score >= self.threshold:
            self.hits += 1
            return self._answers[idx], score
        self.misses += 1
        return None

    def best_match(self, query: str) -> tuple[str, float, str] | None:
        """Return (answer, cosine, matched_question) for the best cache entry,
        regardless of threshold. Returns None only if cache is empty."""
        if not self._embs:
            return None
        q_emb = self._encode(query)
        M = np.stack(self._embs)
        sims = M @ q_emb
        idx = int(np.argmax(sims))
        return self._answers[idx], float(sims[idx]), self._queries[idx]

    def reset(self) -> None:
        """Clear all entries and reset statistics."""
        self._embs.clear()
        self._answers.clear()
        self._queries.clear()
        self.hits = 0
        self.misses = 0
        self.inserts = 0

    @property
    def hit_rate(self) -> float:
        n = self.hits + self.misses
        return self.hits / n if n else 0.0

    @property
    def size(self) -> int:
        return len(self._embs)
