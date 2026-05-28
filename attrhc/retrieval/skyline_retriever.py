"""Sub-goal-aware Skyline Retriever.

Replaces dense retrieval with a Pareto skyline + greedy set-cover approach
that mirrors the cache lookup design:

  For each sub-goal g_k with type τ:
    phi(doc, g_k)  — type-specific score ∈ [0,1]:
      SEMANTIC           → cosine(doc.embedding, g_k.emb)  [full doc text cosine]
      ENTITY             → max cosine(doc.entity_embs, g_k.emb)
                           fallback to cosine(doc.embedding, g_k.emb) if no entity_embs
      TIME               → Jaccard(doc.time_ranges, [g_k.start, g_k.end])
                           fallback to omega if no time_ranges extracted
      NUMERIC            → proximity 1/(1+|Δ|) over doc.numeric_vals
                           fallback to omega if no numeric_vals extracted
      GEO                → max cosine(doc.geo_embs, g_k.emb)
                           fallback to cosine(doc.embedding, g_k.emb) if no geo_embs
      RAW / unknown      → cosine(doc.embedding, g_k.emb)

    omega(doc, q)  = cosine(doc.embedding, q_emb) discretised into B bins ∈ [0,1]

  Coverage condition for doc i over sub-goal k:
    phi[i,k] >= theta_tau AND omega[i] >= theta_omega

  Greedy set-cover selects the minimum set of docs covering all sub-goals.
  Remaining quota is filled by omega-ranked (dense-fallback) documents.
"""

from __future__ import annotations

import numpy as np

from ..decompose.schema import (
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    SemanticSubGoal,
    SubGoal,
    TimeSubGoal,
)
from .content_db import ContentDB, Document


class SkylineRetriever:
    def __init__(
        self,
        db: ContentDB,
        encoder,  # TextEncoder | OpenAIEmbedding
        B: int = 10,
        theta_tau: float = 0.5,
        theta_omega: float = 0.7,
        alpha: float = 0.15,
    ) -> None:
        self.db = db
        self.encoder = encoder
        self.B = B
        self.theta_tau = theta_tau
        self.theta_omega = theta_omega
        self.alpha = alpha

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def retrieve_for_subgoals(
        self,
        sub_goals: list[SubGoal],
        sg_embeddings: dict[int, np.ndarray],
        query_emb: np.ndarray,
        top_k: int = 8,
    ) -> list[tuple[Document, float]]:
        """Retrieval via three scalar signals: Semantics (BLAS) + Attributes + Presence.

        score(doc) = ω(doc, q)  +  alpha × [φ_attr(doc) + φ_pres(doc)]
        Documents below theta_omega are excluded. Returns top-k by score.
        """
        if self.db._dirty:
            self.db._rebuild()
        if not self.db._ids or not sub_goals:
            return self._dense_fill(query_emb, top_k, exclude=set())

        docs = [self.db._docs[did] for did in self.db._ids]
        N = len(docs)
        doc_embs = self.db._matrix   # (N, dim) row-normalised

        # ── ω: Semantics — single BLAS call ──────────────────────────────
        q_n = np.asarray(query_emb, dtype=np.float32)
        q_n = q_n / (np.linalg.norm(q_n) + 1e-9)
        doc_dim = doc_embs.shape[1] if doc_embs.ndim == 2 and N > 0 else 0
        if q_n.shape[0] == doc_dim:
            raw_omega = (doc_embs @ q_n + 1.0) / 2.0   # (N,)
        else:
            raw_omega = np.full(N, 0.5, dtype=np.float32)
        omega = np.round(raw_omega * self.B) / self.B   # score plateau

        # ── φ_attr: Attribute type coverage — O(N × K_sg) scalar ─────────
        attr = _phi_attr_vector(docs, sub_goals)   # (N,)

        # ── φ_pres: Keyword presence — O(N × |text| × K_sg) string ops ───
        terms = _key_terms(sub_goals)
        pres = _phi_pres_vector(docs, terms)       # (N,)

        # ── Combined score with semantic gate ────────────────────────────
        score = omega + self.alpha * (attr + pres)
        score[omega < self.theta_omega] = 0.0      # gate: below threshold → excluded

        # ── Sort and return top-k ─────────────────────────────────────────
        order = np.argsort(-score)
        result = []
        for i in order:
            if len(result) >= top_k:
                break
            if score[i] > 0:
                result.append((docs[i], float(score[i])))
        if not result:
            # All docs below semantic threshold — fall back to omega-ranked
            return self._dense_fill(query_emb, top_k, exclude=set())
        return result

    # ------------------------------------------------------------------
    # Dense fallback (no sub-goals, or empty db)
    # ------------------------------------------------------------------

    def retrieve(self, query: str, top_k: int = 10) -> list[tuple[Document, float]]:
        """Pure dense retrieval — used when no sub-goals are available."""
        q = self.encoder.encode([query])[0] if hasattr(self.encoder, "encode") else self.encoder.encode(query)
        return self.db.search(np.asarray(q, dtype=np.float32), top_k=top_k)

    def retrieve_with_seed(
        self, query: str, seed_ids: list[str], top_k: int = 10
    ) -> list[tuple[Document, float]]:
        """Dense retrieval with seed docs prepended (drop-in for DenseRetriever)."""
        seen: set[str] = set()
        out: list[tuple[Document, float]] = []
        for sid in seed_ids:
            doc = self.db.get(sid)
            if doc is not None and sid not in seen:
                out.append((doc, 1.0))
                seen.add(sid)
            if len(out) >= top_k:
                return out
        q = self.encoder.encode([query])[0]
        for d, s in self.db.search(np.asarray(q, dtype=np.float32), top_k=top_k):
            if d.doc_id in seen:
                continue
            out.append((d, s))
            seen.add(d.doc_id)
            if len(out) >= top_k:
                break
        return out

    def _dense_fill(
        self,
        query_emb: np.ndarray,
        top_k: int,
        exclude: set[str],
    ) -> list[tuple[Document, float]]:
        hits = self.db.search(query_emb, top_k=top_k + len(exclude))
        return [(d, s) for d, s in hits if d.doc_id not in exclude][:top_k]

    def get_doc_candidates(
        self,
        query_emb: np.ndarray,
        top_k: int = 20,
    ) -> list:
        """Return top-k documents by semantic similarity as CandidateItems."""
        from .set_cover import CandidateItem
        if self.db._dirty:
            self.db._rebuild()
        if not self.db._ids:
            return []
        hits = self.db.search(np.asarray(query_emb, dtype=np.float32), top_k=top_k)
        return [
            CandidateItem(source="doc", doc_ids=[doc.doc_id], _doc=doc)
            for doc, _score in hits
        ]


# ------------------------------------------------------------------
# Simplified scalar phi helpers (Presence + Attributes + Semantics)
# ------------------------------------------------------------------

def _key_terms(sub_goals: list) -> list[str]:
    """Extract lowercase key terms from sub-goals for string matching."""
    from ..decompose.schema import EntitySubGoal, TimeSubGoal, NumericSubGoal, GeoSubGoal
    terms: list[str] = []
    for g in sub_goals:
        if isinstance(g, EntitySubGoal) and g.value:
            terms.append(str(g.value).lower())
        elif isinstance(g, TimeSubGoal) and g.start:
            year = str(g.start)[:4]
            if year.isdigit():
                terms.append(year)
        elif isinstance(g, NumericSubGoal) and g.value is not None:
            v = g.value
            terms.append(str(int(v)) if v == int(v) else str(v))
        elif isinstance(g, GeoSubGoal) and g.name:
            terms.append(g.name.lower())
    return terms


def _phi_attr_vector(docs: list, sub_goals: list) -> "np.ndarray":
    """(N,) array: fraction of sub-goal types that each doc has attribute annotations for."""
    import numpy as np
    from ..decompose.schema import EntitySubGoal, TimeSubGoal, NumericSubGoal, GeoSubGoal
    N = len(docs)
    if not sub_goals:
        return np.ones(N, dtype=np.float32)
    K = len(sub_goals)
    out = np.zeros(N, dtype=np.float32)
    for i, doc in enumerate(docs):
        covered = 0
        for g in sub_goals:
            if isinstance(g, EntitySubGoal):
                covered += 1 if doc.entity_embs else 0
            elif isinstance(g, TimeSubGoal):
                covered += 1 if doc.time_ranges else 0
            elif isinstance(g, NumericSubGoal):
                covered += 1 if doc.numeric_vals else 0
            elif isinstance(g, GeoSubGoal):
                covered += 1 if doc.geo_embs else 0
            else:
                covered += 1  # SemanticSubGoal / unknown: always "covered"
        out[i] = covered / K
    return out


def _phi_pres_vector(docs: list, terms: list[str]) -> "np.ndarray":
    """(N,) array: fraction of key terms that appear in each doc's text."""
    import numpy as np
    N = len(docs)
    if not terms:
        return np.ones(N, dtype=np.float32)
    out = np.zeros(N, dtype=np.float32)
    for i, doc in enumerate(docs):
        text_lower = doc.text.lower()
        out[i] = sum(1 for t in terms if t in text_lower) / len(terms)
    return out
