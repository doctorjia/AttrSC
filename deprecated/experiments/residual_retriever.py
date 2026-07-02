"""Residual Query Embedding iterative retriever.

Core idea
---------
After a first-stage retrieval, compute the component of the query vector that
is orthogonal to the span of the retrieved documents.  This *residual* vector
points toward aspects of the query not yet covered and serves as the query for
a second (and optionally third) retrieval round.

Math
----
Let q ∈ ℝᴰ be the query embedding, S₁ = {d₁,...,dₘ} the round-1 hits.

Iterative Gram-Schmidt projection:
    r ← q
    for each dᵢ:
        r ← r − (r·dᵢ / ‖dᵢ‖²) dᵢ
    r ← r / ‖r‖

r is the residual: the component of q orthogonal to every retrieved document.
It is used as the query vector for subsequent rounds.

Two retrieval modes
-------------------
1. ``retrieve(query, top_k)``
   Both rounds use dense search against ContentDB.
   round-1 uses q_vec; round-2 uses the residual of q w.r.t. round-1 docs.

2. ``retrieve_with_hipporag(query, hippo_texts, top_k)``
   Round-1 is provided externally by HippoRAG (list of text strings).
   Round-2 is dense search on the residual of q w.r.t. those texts.
   The HippoRAG texts' embeddings are obtained via text_enc.encode() (batch).

Result ordering
---------------
Round-1 documents come first (in their original rank order), followed by
new round-2 documents (in their residual-similarity order).  Evaluation at
any K truncates this combined list, so:
  - K ≤ round1_k   →  identical to single-shot round-1
  - K > round1_k   →  residual documents fill extra slots
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np

from attrhc.retrieval.content_db import ContentDB, Document

log = logging.getLogger("residual_retriever")


# ── Residual computation ──────────────────────────────────────────────────────

def compute_residual(
    q_vec: np.ndarray,
    doc_embeddings: List[np.ndarray],
) -> np.ndarray:
    """Return the component of q_vec orthogonal to every doc embedding.

    Uses iterative Gram-Schmidt so the result is correct even when doc
    embeddings are correlated (which they usually are).

    Falls back to the normalised q_vec when the residual is near-zero
    (i.e. round-1 docs already cover the whole query direction).
    """
    r = q_vec.astype(np.float64).copy()
    for emb in doc_embeddings:
        d = emb.astype(np.float64)
        d_sq = float(np.dot(d, d))
        if d_sq < 1e-12:
            continue
        r -= (float(np.dot(r, d)) / d_sq) * d

    norm = float(np.linalg.norm(r))
    if norm < 1e-9:
        log.debug("residual near-zero; falling back to original query vector")
        q_norm = float(np.linalg.norm(q_vec))
        return (q_vec / (q_norm + 1e-9)).astype(np.float32)
    return (r / norm).astype(np.float32)


# ── ResidualRetriever ─────────────────────────────────────────────────────────

class ResidualRetriever:
    """Iterative retriever using residual query vectors.

    Parameters
    ----------
    db          : ContentDB holding all passage embeddings.
    text_enc    : Text encoder (``encode([str, ...]) → np.ndarray (N, D)``).
    round1_k    : Number of documents fetched in the first round.
    extra_k     : Number of *new* documents fetched in each subsequent round.
    n_rounds    : Total number of retrieval rounds (≥ 1).
    """

    def __init__(
        self,
        db: ContentDB,
        text_enc,
        round1_k: int = 5,
        extra_k: int = 15,
        n_rounds: int = 2,
    ) -> None:
        self.db = db
        self.text_enc = text_enc
        self.round1_k = round1_k
        self.extra_k = extra_k
        self.n_rounds = n_rounds

    # ── helpers ───────────────────────────────────────────────────────────────

    def _encode(self, query: str) -> np.ndarray:
        q = self.text_enc.encode([query])[0]
        v = np.asarray(q, dtype=np.float32)
        norm = float(np.linalg.norm(v))
        return v / (norm + 1e-9)

    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        """Batch-encode a list of texts; return (N, D) float32 array."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        embs = self.text_enc.encode(texts)
        return np.asarray(embs, dtype=np.float32)

    def _search_new(
        self,
        vec: np.ndarray,
        seen_ids: set[str],
        want: int,
    ) -> List[Tuple[Document, float]]:
        """Dense search, returning up to ``want`` docs not in seen_ids."""
        # Over-fetch to account for duplicates
        fetch = want + len(seen_ids)
        hits = self.db.search(vec, top_k=min(fetch, max(want * 3, 50)))
        out: List[Tuple[Document, float]] = []
        for doc, score in hits:
            if doc.doc_id not in seen_ids:
                out.append((doc, score))
                seen_ids.add(doc.doc_id)
                if len(out) >= want:
                    break
        return out

    # ── public API ────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: int = 20,
    ) -> List[Tuple[Document, float]]:
        """Dense-base iterative retrieval.

        Round 1 uses the original query vector; subsequent rounds use the
        residual of the query w.r.t. all previously retrieved documents.
        Result order: round-1 docs first, then round-2 extras, etc.
        """
        q_vec = self._encode(query)
        seen_ids: set[str] = set()
        all_hits: List[Tuple[Document, float, int]] = []  # (doc, score, round)
        accumulated_embs: List[np.ndarray] = []

        for rnd in range(self.n_rounds):
            want = self.round1_k if rnd == 0 else self.extra_k
            vec = q_vec if rnd == 0 else compute_residual(q_vec, accumulated_embs)

            new_hits = self._search_new(vec, seen_ids, want)
            for doc, score in new_hits:
                all_hits.append((doc, score, rnd))
                accumulated_embs.append(doc.embedding)

        ordered = sorted(all_hits, key=lambda x: (x[2], -x[1]))
        return [(doc, score) for doc, score, _ in ordered[:top_k]]

    def retrieve_with_hipporag(
        self,
        query: str,
        hippo_texts: List[str],
        top_k: int = 20,
    ) -> List[Tuple[Document, float]]:
        """HippoRAG round-1 + dense residual round-2+.

        Parameters
        ----------
        query       : Original question string.
        hippo_texts : Texts returned by HippoRAG.retrieve() (already ranked).
        top_k       : Total documents to return.

        The first ``round1_k`` hippo_texts become round-1 results.  Their
        embeddings are computed via text_enc.encode() (batch call) and used to
        build the residual for subsequent rounds.
        """
        q_vec = self._encode(query)

        # --- Round 1: HippoRAG results (up to round1_k) ---
        r1_texts = hippo_texts[: self.round1_k]
        seen_texts: set[str] = set(r1_texts)
        seen_ids: set[str] = set()

        # Collect round-1 Document objects from ContentDB (best-effort match)
        r1_hits: List[Tuple[Document, float, int]] = []
        r1_embs: List[np.ndarray] = []

        if r1_texts:
            # Batch-encode for residual computation
            r1_enc = self._encode_texts(r1_texts)

            # Look up doc objects in ContentDB by text match
            text_to_doc: dict[str, Document] = {}
            for doc_id, doc in self.db._docs.items():
                if doc.text in seen_texts:
                    text_to_doc[doc.text] = doc

            for idx, txt in enumerate(r1_texts):
                doc = text_to_doc.get(txt)
                if doc is None:
                    # No DB entry for this text (e.g. HippoRAG returned a passage
                    # not in ContentDB).  Create a placeholder.
                    placeholder = Document(
                        doc_id=f"_hippo_{idx}",
                        text=txt,
                        embedding=r1_enc[idx],
                    )
                    r1_hits.append((placeholder, 1.0 - idx * 0.01, 0))
                    r1_embs.append(r1_enc[idx])
                else:
                    if doc.doc_id not in seen_ids:
                        r1_hits.append((doc, 1.0 - idx * 0.01, 0))
                        seen_ids.add(doc.doc_id)
                        r1_embs.append(doc.embedding)

        # --- Rounds 2+ : residual dense search ---
        all_hits: List[Tuple[Document, float, int]] = list(r1_hits)
        accumulated_embs: List[np.ndarray] = list(r1_embs)

        for rnd in range(1, self.n_rounds):
            vec = compute_residual(q_vec, accumulated_embs)
            new_hits = self._search_new(vec, seen_ids, self.extra_k)
            for doc, score in new_hits:
                # Skip texts that came from HippoRAG even if not in DB
                if doc.text in seen_texts:
                    continue
                all_hits.append((doc, score, rnd))
                accumulated_embs.append(doc.embedding)
                seen_texts.add(doc.text)

        ordered = sorted(all_hits, key=lambda x: (x[2], -x[1]))
        return [(doc, score) for doc, score, _ in ordered[:top_k]]
