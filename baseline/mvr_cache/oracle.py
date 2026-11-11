"""Pairwise answer labels; query IDs are identities, never equivalence classes."""
from __future__ import annotations

import numpy as np


class PairwiseAnswerOracle:
    def __init__(self, ids: np.ndarray, vectors: np.ndarray, threshold: float = 0.8):
        if vectors.ndim != 2 or len(ids) != len(vectors) or len(set(map(int, ids))) != len(ids):
            raise ValueError("Expected unique query IDs and one answer vector per query")
        norms = np.linalg.norm(vectors, axis=1)
        if not np.isfinite(vectors).all() or not np.allclose(norms, 1, atol=1e-4):
            raise ValueError("Answer vectors must be finite and normalized")
        self.vectors = vectors
        self.positions = {int(qid): i for i, qid in enumerate(ids)}
        self.threshold = threshold
        self.calls = 0

    def similarity(self, left: int, right: int) -> float:
        # Missing pair-table edges are not negative labels: compute the actual answer cosine.
        return float(np.dot(self.vectors[self.positions[int(left)]], self.vectors[self.positions[int(right)]]))

    def correct(self, left: int, right: int) -> bool:
        return self.similarity(left, right) >= self.threshold

    def answers_similar(self, a: str, b: str, *, id_set_a: int, id_set_b: int) -> bool:
        del a, b
        self.calls += 1
        return self.correct(id_set_a, id_set_b)
