"""ContextCache wrapper — single-turn degenerate case.

ContextCache (github.com/uYanJX/ContextCache) extends GPTCache with a
BatchOptimizedEncoder (transformer + multi-head self-attention) that folds
conversation history into the query embedding for multi-turn dialogue caching.

In the single-turn CRAG setting there is no conversation history to leverage,
so the system degenerates to a standard flat cosine-similarity cache.  We use
the same all-MiniLM-L6-v2 encoder referenced in the ContextCache codebase
and apply a cosine threshold identical to GPTCache, making this a controlled
ablation that isolates the value of multi-turn context signals.

This wrapper is intentionally structurally identical to GPTCacheWrapper so
that experiment runners are interchangeable.
"""
from __future__ import annotations

import logging

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

log = logging.getLogger(__name__)


class ContextCacheWrapper:
    """Single-turn ContextCache: flat cosine cache with all-MiniLM-L6-v2.

    Args:
        capacity:   Max number of entries (FIFO eviction when exceeded).
        threshold:  Cosine similarity threshold for a cache hit.
        model_name: SentenceTransformer encoder.
    """

    def __init__(
        self,
        capacity: int = 500,
        threshold: float = 0.85,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.capacity = capacity
        self.threshold = threshold
        self._model = SentenceTransformer(model_name, device="cpu")
        self._store: list[tuple[np.ndarray, str, str]] = []  # (emb, question, answer)
        self.hits = 0
        self.misses = 0
        self.inserts = 0

    @property
    def size(self) -> int:
        return len(self._store)

    def insert(self, question: str, answer: str) -> None:
        emb = self._model.encode(question, show_progress_bar=False)
        self._store.append((emb, question, answer))
        if len(self._store) > self.capacity:
            self._store.pop(0)
        self.inserts += 1

    def lookup(self, question: str) -> tuple[str, float] | None:
        if not self._store:
            self.misses += 1
            return None

        q_emb = self._model.encode(question, show_progress_bar=False).reshape(1, -1)
        best_ans: str | None = None
        best_sim: float = -1.0

        for emb, _, ans in self._store:
            sim = float(cosine_similarity(q_emb, emb.reshape(1, -1))[0][0])
            if sim > best_sim:
                best_sim, best_ans = sim, ans

        if best_sim >= self.threshold and best_ans is not None:
            self.hits += 1
            return best_ans, best_sim

        self.misses += 1
        return None

    def reset(self) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0
        self.inserts = 0
