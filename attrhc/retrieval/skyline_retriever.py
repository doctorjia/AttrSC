"""Sub-goal-aware Skyline Retriever — three-signal Pareto skyline scoring.

For each query with sub-goals, assigns each document three scalar signals:

    ω        — Semantics: cosine(doc.embedding, q_emb), score-plateau binned.
                Single BLAS call over all N docs. (RAG-Sketch ω)
    φ_attr   — Attributes: fraction of sub-goal types that doc has annotated
                attribute fields for (entity_embs / time_ranges / numeric_vals /
                geo_embs). O(N_pre × K_sg) scalar checks.
    φ_pres   — Presence: fraction of sub-goal key terms (entity names, years,
                numeric values) that appear in doc.text via string matching.
                O(N_pre × |text| × K_sg). (RAG-Sketch φ, soft version)

Retrieval pipeline:
  1. ω BLAS scan over all N docs (fast matrix multiply).
  2. Semantic pre-filter: keep top N_pre=max(top_k×4, 40) docs by ω.
     Ensures returned docs are semantically relevant AND reduces Pareto from
     O(N²) to O(N_pre²) — ~50000× faster on a 10k-doc corpus.
  3. φ_attr, φ_pres computed on N_pre subset only.
  4. Pareto skyline within subset; rank by ω as tiebreaker.

DocumentSkylineCache building uses φ_attr (type richness 0–4) for FPS seeding.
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
        theta_tau: float = 0.5,    # kept for API compat; no longer used in scoring
        theta_omega: float = 0.7,
    ) -> None:
        self.db = db
        self.encoder = encoder
        self.B = B
        self.theta_tau = theta_tau
        self.theta_omega = theta_omega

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
        """Pareto skyline retrieval via three scalar signals: Semantics + Attributes + Presence.

        Pipeline:
          1. ω BLAS scan over all N docs (single matrix multiply).
          2. Semantic pre-filter: restrict to top N_pre=max(top_k*4, 40) docs by ω.
             This ensures every returned doc is among the semantically closest AND
             collapses the O(N²) Pareto computation to O(N_pre²) — ~50000× faster
             on a 10k-doc corpus.
          3. Compute φ_attr, φ_pres on the N_pre pre-filtered subset only.
          4. Pareto skyline within that subset; rank by ω as tiebreaker.
        """
        if self.db._dirty:
            self.db._rebuild()
        if not self.db._ids or not sub_goals:
            return self._dense_fill(query_emb, top_k, exclude=set())

        docs = [self.db._docs[did] for did in self.db._ids]
        N = len(docs)
        doc_embs = self.db._matrix   # (N, dim) row-normalised

        # ── ω: Semantics — single BLAS call over all N docs ──────────────
        q_n = np.asarray(query_emb, dtype=np.float32)
        q_n = q_n / (np.linalg.norm(q_n) + 1e-9)
        doc_dim = doc_embs.shape[1] if doc_embs.ndim == 2 and N > 0 else 0
        if q_n.shape[0] == doc_dim:
            raw_omega = (doc_embs @ q_n + 1.0) / 2.0   # (N,)
        else:
            raw_omega = np.full(N, 0.5, dtype=np.float32)
        omega_all = np.round(raw_omega * self.B) / self.B   # score plateau

        # ── Semantic pre-filter: top N_pre by ω ──────────────────────────
        N_pre = min(N, max(top_k * 4, 40))
        pre_idx = np.argsort(-omega_all)[:N_pre]   # indices into docs[]

        sub_docs  = [docs[i] for i in pre_idx]
        sub_omega = omega_all[pre_idx]

        # ── φ_attr, φ_pres on pre-filtered subset only ───────────────────
        attr = _phi_attr_vector(sub_docs, sub_goals)
        terms = _key_terms(sub_goals)
        pres = _phi_pres_vector(sub_docs, terms)

        # ── Pareto skyline within semantic candidates ─────────────────────
        skyline = _pareto_skyline(sub_omega, attr, pres)   # (N_pre,) bool
        if not skyline.any():
            return self._dense_fill(query_emb, top_k, exclude=set())

        sky_local = np.where(skyline)[0]
        order = sky_local[np.argsort(-sub_omega[sky_local])]
        result = [(sub_docs[int(i)], float(sub_omega[int(i)])) for i in order[:top_k]]
        return result if result else self._dense_fill(query_emb, top_k, exclude=set())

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


def _pareto_skyline(
    omega: "np.ndarray",
    attr: "np.ndarray",
    pres: "np.ndarray",
) -> "np.ndarray":
    """Return boolean mask of Pareto-optimal (non-dominated) documents.

    doc j dominates doc i iff omega[j]>=omega[i] AND attr[j]>=attr[i] AND
    pres[j]>=pres[i], with at least one strict inequality.
    Skyline = {i | no j dominates i}.  O(N²) — fine for N <= 10_000.
    """
    import numpy as np
    N = len(omega)
    if N == 0:
        return np.zeros(0, dtype=bool)
    all_geq = (
        (omega[:, None] >= omega[None, :]) &
        (attr[:, None]  >= attr[None, :]) &
        (pres[:, None]  >= pres[None, :])
    )
    any_strict = (
        (omega[:, None] > omega[None, :]) |
        (attr[:, None]  > attr[None, :]) |
        (pres[:, None]  > pres[None, :])
    )
    dom = all_geq & any_strict          # dom[j, i] = j dominates i
    np.fill_diagonal(dom, False)
    return ~dom.any(axis=0)             # i in skyline iff no j dominates i
