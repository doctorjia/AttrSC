"""Category-aware semantic cache wrapper.

Re-implementation of the category-partitioned caching approach from:
  "Category-Aware Semantic Caching for LLM Inference" (arXiv:2510.26835)

Core idea: maintain one embedding store per semantic category (e.g. domain).
Lookup is restricted to the matching category, reducing false positives from
cross-category template similarity while cutting search space.

Algorithm:
  INSERT: encode prompt, append to category-specific store.
  LOOKUP: encode query, cosine-search ONLY within the matching category,
          return best match if sim >= threshold; else miss.

For CRAG experiments the category is the query domain
(finance / sports / movie / music / open).
"""
from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

log = logging.getLogger(__name__)


class CategoryCacheWrapper:
    """Per-category semantic cache with cosine threshold lookup.

    Args:
        capacity:   Max number of entries. When exceeded, the oldest inserted
                    entry is evicted globally while lookups remain category-local.
        threshold:  Cosine similarity threshold for a cache hit.
        model_name: SentenceTransformer encoder (default all-MiniLM-L6-v2).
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
        # category → list of (embedding, question, answer)
        self._store: dict[str, list[tuple[np.ndarray, str, str]]] = defaultdict(list)
        self._order: list[str] = []
        self.hits = 0
        self.misses = 0
        self.inserts = 0

    # ── public API ────────────────────────────────────────────────────────

    @property
    def size(self) -> int:
        return sum(len(v) for v in self._store.values())

    def insert(self, question: str, answer: str, category: str = "default") -> None:
        emb = self._model.encode(question, show_progress_bar=False)
        self._store[category].append((emb, question, answer))
        self._order.append(category)
        while self.capacity > 0 and self.size > self.capacity and self._order:
            old_category = self._order.pop(0)
            bucket = self._store.get(old_category, [])
            if bucket:
                bucket.pop(0)
            if not bucket and old_category in self._store:
                del self._store[old_category]
        self.inserts += 1

    def lookup(self, question: str, category: str = "default") -> tuple[str, float] | None:
        """Return (answer, score) on hit, None on miss.

        Search is confined to the given category. Queries from a different
        category that happen to be semantically similar will NOT match.
        """
        entries = self._store.get(category, [])
        if not entries:
            self.misses += 1
            return None

        q_emb = self._model.encode(question, show_progress_bar=False).reshape(1, -1)
        best_ans: str | None = None
        best_sim: float = -1.0

        for emb, _, ans in entries:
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
        self._order.clear()
        self.hits = 0
        self.misses = 0
        self.inserts = 0
