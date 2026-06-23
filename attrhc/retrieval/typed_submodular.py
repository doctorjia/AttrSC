"""DEPRECATED — superseded by `attrhc.retrieval.AttrRetriever` per
`docs/retrieval_theory.md` (the production retriever in AttrSC v5).

Reason: the typed-submodular three-phase pipeline (typed candidate pool,
greedy budgeted max-coverage, conditional re-retrieval) is replaced by
typed AND-filtered retrieval.

Kept in place because historical experiment scripts (under
`deprecated/experiments/`) still import from this module. Do not use in
new code.

---

Typed Submodular Retriever (MOSAIC Phase 1–3) — historical reference.

Three-phase retrieval for multi-constraint queries:

  Phase 1 – Typed candidate pool.
      For each typed sub-goal D_k, score all DB docs by the type-specific
      phi function and keep top-N.  Also keep top-N by dense cosine (PlainRAG
      fallback).  Union → candidate pool P.

  Phase 2 – Greedy budgeted max-coverage.
      Iteratively pick d* = argmax_{d∈P\S} Δf(d|S) where
          Δf(d|S) = Σ_k max(0, C(d,D_k) − max_{d'∈S} C(d',D_k))
      Achieves ≥ (1-1/e) of the optimal submodular coverage value.

  Phase 3 – Conditional re-retrieval for D_miss.
      D_miss = {k : max_{d∈S} C(d,D_k) < θ}.
      For each missed dimension, score the full DB by phi and add the
      best uncovered doc to S until budget is exhausted.

C(d, D_k) = phi(d, D_k) as implemented in SkylineRetriever._compute_phi_for_goal:
  TIME    → Jaccard interval overlap (uses sub-goal ISO timestamps, not sg_emb)
  NUMERIC → proximity 1/(1+|goal_val-doc_val|) (uses sub-goal float, not sg_emb)
  ENTITY  → max cosine(doc.entity_embs, sg_emb)  fallback: text cosine
  GEO     → max cosine(doc.geo_embs, sg_emb)     fallback: text cosine
  SEMANTIC → text cosine(doc.embedding, sg_emb)
"""

from __future__ import annotations

import warnings

import numpy as np

warnings.warn(
    "attrhc.retrieval.typed_submodular is DEPRECATED — use "
    "attrhc.retrieval.AttrRetriever instead (per docs/retrieval_theory.md).",
    DeprecationWarning,
    stacklevel=2,
)

from .content_db import ContentDB, Document
from .skyline_retriever import SkylineRetriever
from ..decompose.schema import SemanticSubGoal, SubGoal


class TypedSubmodularRetriever:
    """Greedy submodular max-coverage retriever for typed multi-constraint queries.

    Parameters
    ----------
    db : ContentDB
        Document store (must have typed attribute fields populated by DocEnricher
        for best results; falls back to text cosine when attributes are absent).
    encoder : TextEncoder | OpenAIEmbedding
        Used only for plain dense fallback queries.
    theta_tau : float
        Phi threshold forwarded to SkylineRetriever (used by coverage gating
        inside _compute_phi_for_goal).
    theta_omega : float
        Omega threshold forwarded to SkylineRetriever.
    coverage_threshold : float
        θ for D_miss detection: sub-goal k is considered uncovered when
        max_{d∈S} C(d,D_k) < coverage_threshold after Phase 2.
    phase1_per_dim : int
        Number of top-phi docs to fetch per sub-goal in Phase 1.
    plain_pool_n : int
        Number of top-dense docs to add to the pool from plain retrieval.
    """

    def __init__(
        self,
        db: ContentDB,
        encoder,
        theta_tau: float = 0.5,
        theta_omega: float = 0.5,
        coverage_threshold: float = 0.6,
        phase1_per_dim: int = 20,
        plain_pool_n: int = 30,
    ) -> None:
        self._sky = SkylineRetriever(
            db=db, encoder=encoder, theta_tau=theta_tau, theta_omega=theta_omega
        )
        self.db = db
        self.encoder = encoder
        self.coverage_threshold = coverage_threshold
        self.phase1_per_dim = phase1_per_dim
        self.plain_pool_n = plain_pool_n

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def retrieve_submodular(
        self,
        sub_goals: list[SubGoal],
        sg_embeddings: dict[int, np.ndarray],
        query_emb: np.ndarray,
        budget: int = 8,
        inject_semantic: bool = True,
    ) -> list[tuple[Document, float]]:
        """Three-phase typed submodular retrieval.

        Parameters
        ----------
        sub_goals      : Typed sub-goals decomposed from the query.
        sg_embeddings  : dict k → embedding for sub-goal k.
                         TIME / NUMERIC sub-goals don't need an embedding
                         (phi uses structured values); pass None or zeros.
        query_emb      : Query text embedding used for dense fallback AND
                         the injected SemanticSubGoal (if inject_semantic=True).
        budget         : Maximum number of documents to return.
        inject_semantic: If True (default), prepend a SemanticSubGoal whose phi
                         is text cosine(doc, query).  This guarantees the greedy
                         result is never worse than PlainRAG: the semantic
                         sub-goal acts as a coverage floor and PlainRAG becomes
                         the special case with only one sub-goal.

        Returns
        -------
        List of (Document, score) sorted by selection order
        (coverage priority first, then dense score for Phase-3 fills).
        """
        if inject_semantic:
            semantic_sg = SemanticSubGoal(description="<query>")
            # Prepend: index 0 = semantic, existing sub-goals shift by 1
            sub_goals = [semantic_sg] + list(sub_goals)
            shifted = {k + 1: v for k, v in sg_embeddings.items()}
            q_arr = np.asarray(query_emb, dtype=np.float32)
            q_arr = q_arr / (np.linalg.norm(q_arr) + 1e-9)
            shifted[0] = q_arr
            sg_embeddings = shifted
        if self.db._dirty:
            self.db._rebuild()

        N = len(self.db._ids)
        if N == 0:
            return []
        if not sub_goals:
            return self.db.search(np.asarray(query_emb, dtype=np.float32), top_k=budget)

        K = len(sub_goals)
        all_docs = [self.db._docs[did] for did in self.db._ids]
        doc_embs = self.db._matrix  # (N, dim), row-normalised

        q_n = np.asarray(query_emb, dtype=np.float32)
        q_n = q_n / (np.linalg.norm(q_n) + 1e-9)
        dim_match = (
            doc_embs.ndim == 2
            and doc_embs.shape[0] > 0
            and doc_embs.shape[1] == q_n.shape[0]
        )

        omega_all = (doc_embs @ q_n).astype(np.float32) if dim_match else np.zeros(N, dtype=np.float32)

        # ── Phase 1: Build typed candidate pool ───────────────────────────────
        pool_set: set[int] = set()

        for k, sg in enumerate(sub_goals):
            sg_emb = sg_embeddings.get(k)
            phi = self._sky._compute_phi_for_goal(sg, sg_emb, doc_embs, all_docs)
            if phi is not None:
                n_take = min(self.phase1_per_dim, N)
                if N > n_take:
                    top = np.argpartition(-phi, n_take - 1)[:n_take]
                else:
                    top = np.arange(N)
                pool_set.update(top.tolist())

        n_plain = min(self.plain_pool_n, N)
        if dim_match:
            if N > n_plain:
                plain_top = np.argpartition(-omega_all, n_plain - 1)[:n_plain]
            else:
                plain_top = np.arange(N)
            pool_set.update(plain_top.tolist())

        pool = sorted(pool_set)
        M = len(pool)
        if M == 0:
            return self.db.search(np.asarray(query_emb, dtype=np.float32), top_k=budget)

        pool_arr = np.array(pool, dtype=np.intp)
        pool_docs = [all_docs[i] for i in pool]
        pool_embs = doc_embs[pool_arr]          # (M, dim)
        pool_omega = omega_all[pool_arr]        # (M,)

        # ── Compute phi matrix for pool: phi_mat[m, k] = C(pool_docs[m], D_k) ─
        phi_mat = np.zeros((M, K), dtype=np.float32)
        for k, sg in enumerate(sub_goals):
            sg_emb = sg_embeddings.get(k)
            phi_k = self._sky._compute_phi_for_goal(sg, sg_emb, pool_embs, pool_docs)
            if phi_k is not None:
                phi_mat[:, k] = phi_k
            else:
                # No type-specific phi available → fall back to omega-based proxy
                phi_mat[:, k] = (pool_omega + 1.0) / 2.0

        # ── Phase 2: Greedy budgeted max-coverage ─────────────────────────────
        selected: list[int] = []     # local pool indices
        current_max = np.zeros(K, dtype=np.float32)
        used: set[int] = set()

        for _ in range(min(budget, M)):
            not_used = [i for i in range(M) if i not in used]
            if not not_used:
                break
            nu = np.array(not_used, dtype=np.intp)
            # Δf(d|S) = Σ_k max(0, phi[d,k] - current_max[k])
            gains = np.sum(
                np.maximum(0.0, phi_mat[nu] - current_max[np.newaxis, :]),
                axis=1,
            )
            best_delta = float(np.max(gains))

            if best_delta <= 0.0:
                # Coverage saturated — fill remaining budget in omega order
                remaining_by_omega = sorted(not_used, key=lambda i: -float(pool_omega[i]))
                for i in remaining_by_omega:
                    if len(selected) >= budget:
                        break
                    selected.append(i)
                    used.add(i)
                break

            local_best = int(np.argmax(gains))
            best_i = not_used[local_best]

            selected.append(best_i)
            current_max = np.maximum(current_max, phi_mat[best_i])
            used.add(best_i)

        # ── Phase 3: D_miss conditional re-retrieval ──────────────────────────
        result: list[tuple[Document, float]] = [
            (pool_docs[i], float(pool_omega[i])) for i in selected
        ]
        selected_global: set[int] = {pool[i] for i in selected}
        remaining = budget - len(result)

        if remaining > 0:
            D_miss = [k for k in range(K) if current_max[k] < self.coverage_threshold]
            extra: list[tuple[Document, float]] = []

            for k in D_miss:
                if len(extra) >= remaining:
                    break
                sg = sub_goals[k]
                sg_emb = sg_embeddings.get(k)
                phi_k_all = self._sky._compute_phi_for_goal(sg, sg_emb, doc_embs, all_docs)
                if phi_k_all is None:
                    continue
                for gi in np.argsort(-phi_k_all):
                    if gi not in selected_global:
                        extra.append((all_docs[gi], float(phi_k_all[gi])))
                        selected_global.add(int(gi))
                        if len(extra) >= remaining:
                            break

            # Dense fill for any still-remaining slots
            fill_needed = remaining - len(extra)
            if fill_needed > 0 and dim_match:
                for gi in np.argsort(-omega_all):
                    if int(gi) not in selected_global:
                        extra.append((all_docs[gi], float(omega_all[gi])))
                        selected_global.add(int(gi))
                        fill_needed -= 1
                        if fill_needed <= 0:
                            break

            result.extend(extra)

        return result

    # ------------------------------------------------------------------
    # ScoreSum baseline (pointwise typed score aggregation)
    # ------------------------------------------------------------------

    def retrieve_scoresum(
        self,
        sub_goals: list[SubGoal],
        sg_embeddings: dict[int, np.ndarray],
        query_emb: np.ndarray,
        budget: int = 8,
        inject_semantic: bool = True,
    ) -> list[tuple[Document, float]]:
        """Pointwise typed score aggregation: rank docs by Σ_k phi(d, D_k).

        This is the "combine single-constraint retrievers" baseline.
        Unlike retrieve_submodular, each document is scored independently
        (no marginal-gain accounting for what other selected docs cover).
        Used to isolate the contribution of set-wise submodular optimization
        from typed phi functions alone.
        """
        if inject_semantic:
            semantic_sg = SemanticSubGoal(description="<query>")
            sub_goals = [semantic_sg] + list(sub_goals)
            shifted = {k + 1: v for k, v in sg_embeddings.items()}
            q_arr = np.asarray(query_emb, dtype=np.float32)
            q_arr = q_arr / (np.linalg.norm(q_arr) + 1e-9)
            shifted[0] = q_arr
            sg_embeddings = shifted

        if self.db._dirty:
            self.db._rebuild()

        N = len(self.db._ids)
        if N == 0:
            return []
        if not sub_goals:
            return self.db.search(np.asarray(query_emb, dtype=np.float32), top_k=budget)

        K = len(sub_goals)
        all_docs = [self.db._docs[did] for did in self.db._ids]
        doc_embs = self.db._matrix

        q_n = np.asarray(query_emb, dtype=np.float32)
        q_n = q_n / (np.linalg.norm(q_n) + 1e-9)
        dim_match = (doc_embs.ndim == 2 and doc_embs.shape[0] > 0
                     and doc_embs.shape[1] == q_n.shape[0])
        omega_proxy = (doc_embs @ q_n + 1.0) / 2.0 if dim_match else np.zeros(N)

        phi_mat = np.zeros((N, K), dtype=np.float32)
        for k, sg in enumerate(sub_goals):
            sg_emb = sg_embeddings.get(k)
            phi_k = self._sky._compute_phi_for_goal(sg, sg_emb, doc_embs, all_docs)
            phi_mat[:, k] = phi_k if phi_k is not None else omega_proxy

        scores = phi_mat.sum(axis=1)
        n_take = min(budget, N)
        top_idx = np.argpartition(-scores, n_take - 1)[:n_take] if N > n_take else np.arange(N)
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(all_docs[i], float(scores[i])) for i in top_idx]

    # ------------------------------------------------------------------
    # Dense fallback (drop-in replacement for DenseRetriever)
    # ------------------------------------------------------------------

    def retrieve(self, query: str, top_k: int = 10) -> list[tuple[Document, float]]:
        """Pure dense retrieval — delegates to underlying SkylineRetriever."""
        return self._sky.retrieve(query, top_k=top_k)

    def retrieve_with_seed(
        self, query: str, seed_ids: list[str], top_k: int = 10
    ) -> list[tuple[Document, float]]:
        """Dense retrieval with seed docs — delegates to SkylineRetriever."""
        return self._sky.retrieve_with_seed(query, seed_ids, top_k=top_k)
