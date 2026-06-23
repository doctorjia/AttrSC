"""DEPRECATED — pre-v5 offline document fast-path layer. Not part of
the AttrSC v5 production pipeline (`docs/AttrSC_design_v5.md`).

Reason: a static document-skyline cache (Farthest-Point Sampling by
attribute richness) is superseded by typed AND-filtered retrieval
(`attrhc.retrieval.AttrRetriever`), which evaluates typed constraints
against the full ContentDB at query time.

Kept in place because historical experiment scripts (under
`deprecated/experiments/`) still import from this module. Do not use
in new code.

---

DocumentSkylineCache — static attribute-aware document fast-path layer
(historical reference).

Selects K representative documents from a ContentDB via greedy Farthest-Point
Sampling (FPS) weighted by attribute richness, then exposes them as a mini
ContentDB for fast-path SkylineRetriever lookups.

The cache is *static* (built once at corpus-construction time, not updated
online).  No answers or QA pairs are stored — the LLM regenerates answers
from the retrieved context, so there is no false-positive answer risk.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np

warnings.warn(
    "attrhc.retrieval.doc_skyline_cache is DEPRECATED — not part of "
    "AttrSC v5. Use attrhc.retrieval.AttrRetriever instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .content_db import ContentDB, Document
from .skyline_retriever import SkylineRetriever

log = logging.getLogger(__name__)


def _richness(doc: Document) -> int:
    """Attribute type coverage: number of distinct attribute types present (0–4)."""
    return (
        int(len(doc.entity_embs) > 0) +
        int(len(doc.time_ranges) > 0) +
        int(len(doc.numeric_vals) > 0) +
        int(len(doc.geo_embs) > 0)
    )


@dataclass
class DocumentSkylineCache:
    """K attribute-diverse representative documents selected from a ContentDB.

    Usage::

        dsc = DocumentSkylineCache.build(full_db, k=2000)
        fast_retr = dsc.make_retriever(text_enc)
        hits = fast_retr.retrieve_for_subgoals(sub_goals, sg_embs, q_emb, top_k=8)
    """

    doc_ids: list[str]
    _mini_db: ContentDB

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        db: ContentDB,
        k: int | None = None,
        *,
        richness_floor: int = 0,
        min_diversity: float = 0.05,
    ) -> "DocumentSkylineCache":
        """Select diverse, attribute-rich documents from *db* via greedy FPS.

        Algorithm:
        1. Filter to docs with richness >= richness_floor (default: keep all).
        2. seed = document with highest richness (ties broken by first occurrence).
        3. Repeat, selecting next = argmax_i( min_dist_i × log(1 + richness_i) ):
           - If k is given: stop after exactly k docs.
           - If k is None (auto mode): stop when the next candidate's cosine
             distance to the nearest selected doc drops below min_diversity —
             i.e., every remaining doc is already "covered" by the cache.
        4. Build a mini ContentDB from the selected documents.

        Args:
            db:             Source ContentDB (must have embeddings).
            k:              Number of documents to select. None = auto-terminate
                            based on min_diversity (data-driven cache size).
            richness_floor: Ignore documents whose attribute richness is below
                            this threshold (0 = keep all).
            min_diversity:  Auto-mode only. Stop when the next candidate's
                            cosine distance to the nearest selected doc is below
                            this threshold (cosine distance ∈ [0, 2]; 0.05
                            ≈ cosine similarity > 0.95 → already covered).
        """
        all_ids = db.doc_ids()
        if not all_ids:
            raise ValueError("DocumentSkylineCache.build: ContentDB is empty")

        # Filter candidates
        candidates: list[Document] = []
        for did in all_ids:
            doc = db.get(did)
            if doc is None:
                continue
            if _richness(doc) >= richness_floor:
                candidates.append(doc)

        if not candidates:
            log.warning("No docs pass richness_floor=%d; falling back to all docs", richness_floor)
            candidates = [db.get(did) for did in all_ids if db.get(did) is not None]  # type: ignore[misc]

        n = len(candidates)
        auto_mode = k is None
        max_k = n if auto_mode else min(k, n)
        log.info(
            "DocumentSkylineCache.build: %s mode, %d candidates%s",
            "auto" if auto_mode else f"k={max_k}",
            n,
            f", min_diversity={min_diversity}" if auto_mode else "",
        )

        # Row-normalise embeddings for cosine arithmetic
        embs = np.stack([c.embedding for c in candidates]).astype(np.float32)  # (n, dim)
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
        embs_n = embs / norms  # (n, dim) normalised

        richnesses = np.array([_richness(c) for c in candidates], dtype=np.float32)
        log_rich = np.log1p(richnesses)  # (n,)

        # Seed: highest richness
        seed_idx = int(np.argmax(richnesses))
        selected: list[int] = [seed_idx]

        # min cosine distance to any selected doc — track incrementally
        # distance ∈ [0, 2] for normalised vectors (1 − cos_sim ∈ [0, 2])
        min_dist = np.full(n, 2.0, dtype=np.float32)  # initialise to max distance
        _update_min_dist(embs_n, min_dist, seed_idx)  # sets min_dist[seed_idx] = 0

        while len(selected) < max_k:
            # score = min_dist × log(1 + richness)
            scores = min_dist * log_rich
            next_idx = int(np.argmax(scores))

            if auto_mode:
                # Stop when the best remaining candidate is already "covered"
                # (within min_diversity cosine distance of some selected doc)
                if min_dist[next_idx] < min_diversity:
                    log.info(
                        "Auto-stop at %d docs: next candidate min_dist=%.4f < %.4f",
                        len(selected), min_dist[next_idx], min_diversity,
                    )
                    break
            else:
                if scores[next_idx] <= 0.0:
                    # Remaining docs have zero richness AND zero distance — add by order
                    selected_set = set(selected)
                    for i in range(n):
                        if i not in selected_set:
                            next_idx = i
                            break
                    else:
                        break

            selected.append(next_idx)
            min_dist[next_idx] = 0.0
            _update_min_dist(embs_n, min_dist, next_idx)

        # Build mini ContentDB
        mini_db = ContentDB(dim=db.dim)
        for idx in selected:
            mini_db.add_attributed(candidates[idx])

        selected_ids = [candidates[i].doc_id for i in selected]
        log.info("DocumentSkylineCache built: %d docs selected", len(selected_ids))
        return cls(doc_ids=selected_ids, _mini_db=mini_db)

    # ------------------------------------------------------------------
    # Retriever factory
    # ------------------------------------------------------------------

    def make_retriever(
        self,
        text_enc,
        *,
        theta_tau: float = 0.5,
        theta_omega: float = 0.7,
    ) -> SkylineRetriever:
        """Return a SkylineRetriever backed by the mini ContentDB."""
        return SkylineRetriever(
            db=self._mini_db,
            encoder=text_enc,
            theta_tau=theta_tau,
            theta_omega=theta_omega,
        )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.doc_ids)

    def richness_stats(self) -> dict:
        """Summary statistics of attribute richness across selected docs."""
        vals = [_richness(self._mini_db.get(did)) for did in self.doc_ids  # type: ignore[arg-type]
                if self._mini_db.get(did) is not None]
        if not vals:
            return {}
        arr = np.array(vals, dtype=float)
        return {
            "n": len(vals),
            "mean_richness": float(arr.mean()),
            "median_richness": float(np.median(arr)),
            "max_richness": float(arr.max()),
            "nonzero_frac": float((arr > 0).mean()),
        }


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _update_min_dist(
    embs_n: np.ndarray,
    min_dist: np.ndarray,
    new_idx: int,
) -> None:
    """Update min_dist in-place: for each doc, recompute distance to new_idx."""
    new_emb = embs_n[new_idx]  # (dim,)
    cos_sim = embs_n @ new_emb  # (n,)
    dist_to_new = 1.0 - cos_sim  # (n,) ∈ [0, 2]
    np.minimum(min_dist, dist_to_new, out=min_dist)
    min_dist[new_idx] = 0.0
