"""Krites semantic cache wrapper.

Re-implementation of the two-tier asynchronous verified caching approach from:
  "Krites: Asynchronous Verified Semantic Caching" (arXiv:2602.13165v2)

Algorithm (Algorithm 2 from the paper):
  Two cache tiers:
    static  — warmup entries (pre-vetted gold answers, read-only)
    dynamic — test-time entries (populated from backend responses)

  LOOKUP(q):
    1. sim_s = NearestNeighbor(static, q)
       if sim_s >= tau → return static hit  (no verification needed)
    2. sim_d = NearestNeighbor(dynamic, q)
       if sim_d >= tau → return dynamic hit  (no verification needed)
    3. MISS → caller calls backend (RAG+LLM) → caller inserts to dynamic
    4. if sim_s in [sigma_min, tau) → grey_zone=True
         → caller calls verify_and_promote() AFTER generating backend answer
         → judge: J(q, cached_q, cached_a) → YES/NO
         → if YES: insert (q, cached_a) into dynamic for future reuse

  VerifyAndPromote runs AFTER the main response is returned, making it
  "asynchronous" in production. In our synchronous batch experiment it runs
  immediately after generation; judge tokens are reported as pre_gen_* to
  distinguish them from generation tokens.

Threshold: tau_static = tau_dynamic = tau (same value, paper convention).
sigma_min: lower grey-zone bound (default 0.0 → all static misses trigger verify).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

if TYPE_CHECKING:
    from attrhc.llm.base import LLMBackend

log = logging.getLogger(__name__)

KRITES_JUDGE_SYSTEM = "You are a strict semantic cache verifier. Answer only YES or NO."
KRITES_JUDGE_TMPL = """\
Cached query: {cached_query}
New query:    {new_query}
Cached answer: {cached_answer}

Is the cached answer a correct and complete answer to the new query?
Reply with exactly one word: YES or NO."""


@dataclass
class KritesLookupResult:
    """Result from KritesWrapper.lookup(), consumed by KritesRunner."""
    hit: bool
    answer: str
    sim: float
    tier: str                              # "static" | "dynamic" | "miss"
    grey_zone: bool                        # True → caller should verify_and_promote()
    static_candidate: tuple[str, str] | None = None  # (cached_q, cached_a) for judge


class KritesWrapper:
    """Two-tier semantic cache with asynchronous LLM verification.

    Args:
        capacity:   Max dynamic-cache entries (FIFO eviction).
        threshold:  Cosine hit threshold tau (applied to both tiers).
        sigma_min:  Grey-zone lower bound (default 0.0).
        model_name: SentenceTransformer encoder.
    """

    def __init__(
        self,
        capacity: int = 500,
        threshold: float = 0.85,
        sigma_min: float = 0.0,
        model_name: str = "all-MiniLM-L6-v2",
        sentence_model: Any | None = None,
    ) -> None:
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        if not 0.0 <= sigma_min <= threshold <= 1.0:
            raise ValueError("require 0 <= sigma_min <= threshold <= 1")
        self.capacity = capacity
        self.threshold = threshold
        self.sigma_min = sigma_min
        self._model = (
            sentence_model
            if sentence_model is not None
            else SentenceTransformer(model_name, device="cpu")
        )
        # static tier: list of (emb, question, answer) — never evicted
        self._static: list[tuple[np.ndarray, str, str]] = []
        # dynamic tier: list of (emb, question, answer) — FIFO eviction
        self._dynamic: list[tuple[np.ndarray, str, str]] = []
        self.hits_static = 0
        self.hits_dynamic = 0
        self.misses = 0
        self.promotions = 0
        self.inserts_static = 0
        self.inserts_dynamic = 0

    # ── public API ────────────────────────────────────────────────────────

    @property
    def size(self) -> int:
        return len(self._static) + len(self._dynamic)

    def insert_static(self, question: str, answer: str) -> None:
        emb = self._model.encode(question, show_progress_bar=False)
        self._static.append((emb, question, answer))
        self.inserts_static += 1

    def insert_dynamic(self, question: str, answer: str) -> None:
        emb = self._model.encode(question, show_progress_bar=False)
        self._dynamic.append((emb, question, answer))
        if len(self._dynamic) > self.capacity:
            self._dynamic.pop(0)
        self.inserts_dynamic += 1

    def lookup(self, question: str) -> KritesLookupResult:
        """Two-tier lookup. Returns KritesLookupResult with grey_zone flag."""
        q_emb = self._model.encode(question, show_progress_bar=False).reshape(1, -1)

        # Step 1: static tier
        sim_s, best_static = self._best_match(q_emb, self._static)
        if sim_s >= self.threshold and best_static is not None:
            self.hits_static += 1
            return KritesLookupResult(
                hit=True, answer=best_static[2], sim=sim_s,
                tier="static", grey_zone=False,
            )

        # Step 2: dynamic tier
        sim_d, best_dynamic = self._best_match(q_emb, self._dynamic)
        if sim_d >= self.threshold and best_dynamic is not None:
            self.hits_dynamic += 1
            return KritesLookupResult(
                hit=True, answer=best_dynamic[2], sim=sim_d,
                tier="dynamic", grey_zone=False,
            )

        # MISS — determine grey zone
        self.misses += 1
        grey = (best_static is not None and self.sigma_min <= sim_s < self.threshold)
        return KritesLookupResult(
            hit=False, answer="", sim=max(sim_s, sim_d),
            tier="miss", grey_zone=grey,
            static_candidate=(best_static[1], best_static[2]) if grey and best_static else None,
        )

    def verify_and_promote(
        self,
        query: str,
        cached_q: str,
        cached_a: str,
        judge_llm: "LLMBackend",
    ) -> dict:
        """Run LLM judge; if approved, upsert (query, cached_a) into dynamic.

        Returns judge_usage dict with prompt_tokens / completion_tokens.
        """
        _, judge_usage = self.verify_candidate(
            query=query,
            cached_q=cached_q,
            cached_a=cached_a,
            judge_llm=judge_llm,
            promote=True,
        )
        return judge_usage

    def verify_candidate(
        self,
        query: str,
        cached_q: str,
        cached_a: str,
        judge_llm: "LLMBackend",
        *,
        promote: bool = False,
    ) -> tuple[bool, dict]:
        """Judge one grey-zone candidate and optionally promote it.

        The returned boolean lets pairwise evaluators score Krites' verified
        reuse decision immediately instead of discarding the asynchronous
        promotion merely because an isolated episode has no later query.
        """
        resp = judge_llm.generate(
            KRITES_JUDGE_TMPL.format(
                cached_query=cached_q,
                new_query=query,
                cached_answer=cached_a,
            ),
            system=KRITES_JUDGE_SYSTEM,
        )
        judge_usage = resp.usage or {}
        accepted = resp.text.strip().lower().split(maxsplit=1)[0].strip(".,:;!?") == "yes"
        if accepted and promote:
            self.insert_dynamic(query, cached_a)
            self.promotions += 1
            log.debug("Krites: promoted '%s' → dynamic cache", query[:60])
        return accepted, judge_usage

    def reset(self) -> None:
        self._static.clear()
        self._dynamic.clear()
        self.hits_static = 0
        self.hits_dynamic = 0
        self.misses = 0
        self.promotions = 0
        self.inserts_static = 0
        self.inserts_dynamic = 0

    # ── internals ─────────────────────────────────────────────────────────

    def _best_match(
        self,
        q_emb: np.ndarray,
        store: list[tuple[np.ndarray, str, str]],
    ) -> tuple[float, tuple[np.ndarray, str, str] | None]:
        if not store:
            return -1.0, None
        best_entry = None
        best_sim = -1.0
        for entry in store:
            sim = float(cosine_similarity(q_emb, entry[0].reshape(1, -1))[0][0])
            if sim > best_sim:
                best_sim, best_entry = sim, entry
        return best_sim, best_entry
