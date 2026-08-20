"""Cortex semantic cache wrapper.

Re-implementation of the two-stage caching approach from:
  "Cortex: Achieving Low-Latency, Cost-Efficient Remote Data Access For LLM
   via Semantic-Aware Knowledge Caching" (arXiv:2509.17360)

Algorithm:
  INSERT: encode prompt, store (embedding, question, answer).
  LOOKUP (two stages):
    Stage 1 — ANN filter: find best cosine match; if sim < tau_sim → miss.
    Stage 2 — LLM judge: prompt the judge LLM with (cached_q, new_q, cached_a);
               if judge returns YES → hit; else → miss.

The judge LLM is called on every Stage-1 pass.  Its token costs are returned
separately so the caller can record them as pre_gen_* tokens, distinct from
the main generation cost incurred on a miss.

When judge_llm is None the second stage is skipped (useful for ablations and
smoke testing).
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

if TYPE_CHECKING:
    from attrhc.llm.base import LLMBackend

log = logging.getLogger(__name__)

CORTEX_JUDGE_SYSTEM = (
    "You are a strict cache-hit evaluator. "
    "Answer only YES or NO."
)
CORTEX_JUDGE_TMPL = """\
Cached query: {cached_query}
New query:    {new_query}
Cached answer: {cached_answer}

Does the cached answer correctly and completely answer the new query?
Reply with exactly one word: YES or NO."""


class CortexWrapper:
    """Two-stage semantic cache: cosine filter + LLM semantic judge.

    Args:
        capacity:      Max entries (FIFO eviction).
        sim_threshold: Stage-1 cosine threshold (paper default 0.9).
        model_name:    SentenceTransformer encoder.
        judge_llm:     LLM backend for the semantic judge.  None = skip Stage 2.

    lookup() return contract:
        None                  — Stage-1 miss (cosine < sim_threshold); no judge called.
        ("", sim, usage)      — Stage-2 judge returned NO; tokens spent, treat as miss.
        (answer, sim, usage)  — Stage-2 judge returned YES; use cached answer.

    Callers distinguish a judge-reject from a Stage-1 miss by checking
    ``result is not None``, and distinguish a judge-reject from a hit by
    checking ``bool(answer)``.
    """

    def __init__(
        self,
        capacity: int = 500,
        sim_threshold: float = 0.9,
        model_name: str = "all-MiniLM-L6-v2",
        judge_llm: "LLMBackend | None" = None,
        sentence_model: Any | None = None,
    ) -> None:
        self.capacity = capacity
        self.sim_threshold = sim_threshold
        self._model = (
            sentence_model
            if sentence_model is not None
            else SentenceTransformer(model_name, device="cpu")
        )
        self.judge_llm = judge_llm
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

    def lookup(self, question: str) -> tuple[str, float, dict] | None:
        """Two-stage lookup.

        Returns:
            None                — Stage-1 miss; no judge called.
            ("", sim, usage)    — Stage-2 judge NO; tokens charged, treat as miss.
            (answer, sim, usage)— Stage-2 judge YES; cache hit.
        """
        if not self._store:
            self.misses += 1
            return None

        q_emb = self._model.encode(question, show_progress_bar=False).reshape(1, -1)
        best_idx: int = -1
        best_sim: float = -1.0

        for i, (emb, _, _) in enumerate(self._store):
            sim = float(cosine_similarity(q_emb, emb.reshape(1, -1))[0][0])
            if sim > best_sim:
                best_sim, best_idx = sim, i

        # Stage 1: cosine gate
        if best_sim < self.sim_threshold:
            self.misses += 1
            return None

        cached_q = self._store[best_idx][1]
        cached_a = self._store[best_idx][2]

        # Stage 2: LLM judge
        if self.judge_llm is None:
            self.hits += 1
            return cached_a, best_sim, {}

        resp = self.judge_llm.generate(
            CORTEX_JUDGE_TMPL.format(
                cached_query=cached_q,
                new_query=question,
                cached_answer=cached_a,
            ),
            system=CORTEX_JUDGE_SYSTEM,
        )
        judge_usage = resp.usage or {}

        if "yes" in resp.text.strip().lower()[:10]:
            self.hits += 1
            return cached_a, best_sim, judge_usage

        # Judge rejected — tokens charged, treat as miss (empty-string sentinel)
        self.misses += 1
        return "", best_sim, judge_usage

    def reset(self) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0
        self.inserts = 0
