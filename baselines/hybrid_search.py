"""Hybrid search baseline (EXP-N2) — BM25 + BGE dense + RRF fusion.

Standard hybrid retrieval pipeline:
  1. Tokenize docs and queries for BM25
  2. BM25 scores → top-N sparse candidates
  3. BGE dense cosine scores → top-N dense candidates
  4. Reciprocal Rank Fusion (RRF) merges both lists
  5. Return top-k from fused ranking

Reference: "Reciprocal Rank Fusion outperforms Condorcet and individual Rank
Learning Methods" (Cormack et al. 2009).  RRF: score(d) = Σ 1/(k + rank_i(d))
with k=60 typical.

Comparison target: what does lexical+sparse retrieval add over pure dense
on CRAG? Pure dense (bge + 3-signal Pareto) is our best Skyline. This
baseline shows whether keyword-match helps.
"""
from __future__ import annotations

import logging
import re
import time
from typing import TYPE_CHECKING

import numpy as np
from rank_bm25 import BM25Okapi

if TYPE_CHECKING:
    from attrhc.retrieval.content_db import ContentDB

log = logging.getLogger(__name__)


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(s: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(s or "")]


class HybridSearchRetriever:
    """BM25 + BGE dense + RRF (k=60) hybrid retriever.

    Build once with the full DB; queries are run-time cheap.
    """

    def __init__(
        self,
        db: "ContentDB",
        encoder,
        top_k: int = 8,
        bm25_top_n: int = 40,
        dense_top_n: int = 40,
        rrf_k: int = 60,
    ):
        self.db = db
        self.encoder = encoder
        self.top_k = top_k
        self.bm25_top_n = bm25_top_n
        self.dense_top_n = dense_top_n
        self.rrf_k = rrf_k

        # Build BM25 index over doc texts
        if db._dirty:
            db._rebuild()
        self._doc_ids = list(db._ids)
        self._docs = [db._docs[did] for did in self._doc_ids]
        self._doc_texts = [d.text for d in self._docs]
        self._tokenized_corpus = [_tokenize(t) for t in self._doc_texts]
        self._bm25 = BM25Okapi(self._tokenized_corpus)
        log.info("HybridSearchRetriever: indexed %d docs for BM25", len(self._doc_texts))

    def retrieve(self, query: str, top_k: int | None = None):
        top_k = top_k or self.top_k
        if not self._doc_ids:
            return []

        # BM25 sparse ranking
        q_tokens = _tokenize(query)
        bm25_scores = self._bm25.get_scores(q_tokens)
        bm25_top_idx = np.argsort(-bm25_scores)[: self.bm25_top_n]

        # Dense ranking
        q_emb = self._embed(query)
        dense_hits = self.db.search(q_emb, top_k=self.dense_top_n)
        dense_top_ids = [d.doc_id for d, _ in dense_hits]
        dense_id_to_rank = {did: r for r, did in enumerate(dense_top_ids)}

        # RRF fusion
        rrf: dict[str, float] = {}
        for r, did in enumerate(bm25_top_idx):
            doc_id = self._doc_ids[did]
            rrf[doc_id] = rrf.get(doc_id, 0.0) + 1.0 / (self.rrf_k + r + 1)
        for doc_id, r in dense_id_to_rank.items():
            rrf[doc_id] = rrf.get(doc_id, 0.0) + 1.0 / (self.rrf_k + r + 1)

        # Sort by RRF, take top-k
        ranked = sorted(rrf.items(), key=lambda kv: -kv[1])[:top_k]
        out = []
        for doc_id, _ in ranked:
            idx = self._doc_ids.index(doc_id)
            out.append((self._docs[idx], 0.0))  # score is just rank
        return out

    def _embed(self, query: str) -> np.ndarray:
        if hasattr(self.encoder, "encode"):
            emb = self.encoder.encode([query])[0]
        else:
            emb = self.encoder.encode(query)
        return np.asarray(emb, dtype=np.float32)
