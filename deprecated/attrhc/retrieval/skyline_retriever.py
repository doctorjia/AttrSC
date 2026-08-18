"""DEPRECATED — superseded by `attrhc.retrieval.AttrRetriever` per
`docs/retrieval_theory.md` (the production retriever in AttrSC v5).

Reason: the 3-D φ Pareto skyline (ω, φ_attr, φ_pres) is replaced by the
typed AND-filter pipeline: BLAS pre-filter → typed AND-filter →
cosine re-rank with backfill.

Kept in place because historical experiment scripts (under
`deprecated/experiments/`) still import from this module. Do not use in
new code.

---

Sub-goal-aware Skyline Retriever — three-signal Pareto skyline scoring
(historical reference).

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

import warnings

import numpy as np

warnings.warn(
    "attrhc.retrieval.skyline_retriever is DEPRECATED — use "
    "attrhc.retrieval.AttrRetriever instead (per docs/retrieval_theory.md).",
    DeprecationWarning,
    stacklevel=2,
)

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
    # Ablation mode constants
    PHI_ATTR_FULL      = "full"        # typed-cosine + range/±5% (production)
    PHI_ATTR_NO_ATTR   = "no-attr"     # φ_attr = 0 (degenerate to ω + φ_pres Pareto)
    PHI_ATTR_TEXT_ONLY = "text-only"   # entity/geo use substring instead of cosine

    PHI_PRES_FULL    = "full"          # substring + semantic soft cosine (production)
    PHI_PRES_NO_PRES = "no-pres"       # φ_pres = 0 (degenerate to ω + φ_attr Pareto)

    SCORE_THREE_SIGNAL = "three-signal"  # Pareto(ω, φ_attr, φ_pres) — production
    SCORE_OMEGA_ONLY   = "omega-only"    # pure cosine top-k (no Pareto)
    SCORE_LINEAR       = "linear"        # 0.6ω + 0.3φ_attr + 0.1φ_pres (linear comb.)

    # A1 ablation: ω signal control
    OMEGA_FULL        = "full"        # plateau-cosine (B=10, production)
    OMEGA_NO_OMEGA    = "no-omega"    # ω = 0.5 constant (Pareto degenerates to 2-D)
    OMEGA_NO_PLATEAU  = "no-plateau"  # raw cosine, B=1 (no discretization)

    def __init__(
        self,
        db: ContentDB,
        encoder,  # TextEncoder | OpenAIEmbedding
        B: int = 10,
        theta_tau: float = 0.5,    # kept for API compat; no longer used in scoring
        theta_omega: float = 0.7,
        phi_attr_mode: str = "full",
        phi_pres_mode: str = "full",
        score_mode: str = "three-signal",
        omega_mode: str = "full",   # A1 ablation
        # linear-mode weights
        linear_w_omega: float = 0.6,
        linear_w_attr:  float = 0.3,
        linear_w_pres:  float = 0.1,
    ) -> None:
        self.db = db
        self.encoder = encoder
        self.B = B
        self.theta_tau = theta_tau
        self.theta_omega = theta_omega
        self.phi_attr_mode = phi_attr_mode
        self.phi_pres_mode = phi_pres_mode
        self.score_mode = score_mode
        self.omega_mode = omega_mode
        self.linear_w_omega = linear_w_omega
        self.linear_w_attr = linear_w_attr
        self.linear_w_pres = linear_w_pres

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
        if self.omega_mode == self.OMEGA_NO_OMEGA:
            # A1-no-omega: ω is constant 0.5, Pareto degenerates to 2-D (φ_attr, φ_pres).
            # Note: pre-filter below becomes arbitrary (all ω equal) — result is
            # not strictly reproducible across doc orderings.
            omega_all     = np.full(N, 0.5, dtype=np.float32)
            omega_all_raw = omega_all.copy()
        else:
            if q_n.shape[0] == doc_dim:
                raw_omega = (doc_embs @ q_n + 1.0) / 2.0   # (N,)
            else:
                raw_omega = np.full(N, 0.5, dtype=np.float32)
            omega_all_raw = raw_omega
            # A1-no-plateau: B=1 means no discretization (Pareto degenerates to 1-D ω sort)
            B = 1 if self.omega_mode == self.OMEGA_NO_PLATEAU else self.B
            omega_all = np.round(raw_omega * B) / B        # for Pareto (allow ties)

        # ── Semantic pre-filter: top N_pre by raw ω (preserves true cosine order) ──
        N_pre = min(N, max(top_k * 4, 40))
        pre_idx = np.argsort(-omega_all_raw)[:N_pre]   # indices into docs[]

        sub_docs      = [docs[i] for i in pre_idx]
        sub_omega     = omega_all[pre_idx]              # plateau'd, for Pareto
        sub_omega_raw = omega_all_raw[pre_idx]          # raw, for tie-breaking

        # ── φ_attr, φ_pres on pre-filtered subset only ───────────────────
        attr = _phi_attr_vector(sub_docs, sub_goals, sg_embeddings,
                                 mode=self.phi_attr_mode)
        pres = _phi_pres_vector(sub_docs, sub_goals, sg_embeddings, q_n,
                                 mode=self.phi_pres_mode)

        # ── A4 ablation: omega-only / linear shortcut ─────────────────────
        if self.score_mode == self.SCORE_OMEGA_ONLY:
            # Skip Pareto; just sort by raw ω within pre-filter
            order = np.argsort(-sub_omega_raw)[:top_k]
            return [(sub_docs[int(i)], float(sub_omega_raw[int(i)])) for i in order]
        if self.score_mode == self.SCORE_LINEAR:
            # Linear combination — single ranked list
            score = (self.linear_w_omega * sub_omega_raw
                     + self.linear_w_attr * attr
                     + self.linear_w_pres * pres)
            order = np.argsort(-score)[:top_k]
            return [(sub_docs[int(i)], float(sub_omega_raw[int(i)])) for i in order]

        # ── Pareto skyline within semantic candidates ─────────────────────
        skyline = _pareto_skyline(sub_omega, attr, pres)   # (N_pre,) bool
        if not skyline.any():
            return self._dense_fill(query_emb, top_k, exclude=set())

        # Skyline first (priority), then backfill from non-skyline by raw ω so
        # the LLM gets a full top_k context. Within each group, use raw ω as
        # tie-breaker (plateau collapses many ties otherwise).
        sky_local    = np.where(skyline)[0]
        nonsky_local = np.where(~skyline)[0]
        sky_order    = sky_local[np.argsort(-sub_omega_raw[sky_local])]
        nonsky_order = nonsky_local[np.argsort(-sub_omega_raw[nonsky_local])]
        merged       = np.concatenate([sky_order, nonsky_order])[:top_k]
        result = [(sub_docs[int(i)], float(sub_omega_raw[int(i)])) for i in merged]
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


def _phi_attr_vector(
    docs: list,
    sub_goals: list,
    sg_embeddings: "dict[int, np.ndarray] | None" = None,
    mode: str = "full",
) -> "np.ndarray":
    """(N,) array: mean similarity of each doc's typed attrs to query sub-goals.

    Modes (A2 ablation):
      "full"      — typed-cosine (entity/geo) + range-overlap (time) + ±5% (numeric)
      "no-attr"   — return zeros (degenerate to ω + φ_pres Pareto)
      "text-only" — force substring matching for entity/geo (skip embedding path)

    For each typed sub-goal (Entity/Time/Numeric/Geo) we compute a [0,1] match
    score against the corresponding doc field, then average. SemanticSubGoals
    are skipped (their signal is ω). If a query has only Semantic sub-goals,
    every doc gets 1.0 (neutral — don't penalize, let ω rank).
    """
    import numpy as np
    from ..decompose.schema import (
        EntitySubGoal, TimeSubGoal, NumericSubGoal, GeoSubGoal, SemanticSubGoal,
    )

    N = len(docs)
    if mode == "no-attr":
        return np.zeros(N, dtype=np.float32)

    typed_goals = [(k, g) for k, g in enumerate(sub_goals)
                   if not isinstance(g, SemanticSubGoal)]
    if not typed_goals:
        return np.ones(N, dtype=np.float32)

    sg_embeddings = sg_embeddings or {}
    out = np.zeros(N, dtype=np.float32)
    for i, doc in enumerate(docs):
        scores = []
        for k, g in typed_goals:
            if isinstance(g, EntitySubGoal):
                scores.append(_entity_match(g, doc, sg_embeddings.get(k),
                                              embedding=mode != "text-only"))
            elif isinstance(g, TimeSubGoal):
                scores.append(_time_match(g, doc))
            elif isinstance(g, NumericSubGoal):
                scores.append(_numeric_match(g, doc))
            elif isinstance(g, GeoSubGoal):
                scores.append(_geo_match(g, doc, sg_embeddings.get(k),
                                          embedding=mode != "text-only"))
        out[i] = float(np.mean(scores)) if scores else 0.0
    return out


def _entity_match(g, doc, sg_emb, embedding: bool = True) -> float:
    """Max cosine between sub-goal entity embedding and doc.entity_embs.

    Falls back to substring match if either embedding is missing, dim
    mismatch, or `embedding=False` (A2 text-only mode).
    """
    import numpy as np
    if embedding and doc.entity_embs and sg_emb is not None:
        sg = np.asarray(sg_emb, dtype=np.float32)
        sg_n = sg / (np.linalg.norm(sg) + 1e-9)
        sims = []
        for e in doc.entity_embs:
            e = np.asarray(e, dtype=np.float32)
            e_n = e / (np.linalg.norm(e) + 1e-9)
            # Defensive: skip embs with mismatched dim (e.g. 8d GeoEncoder
            # sg vs 768d text-encoder doc fallback). Mirrors
            # _phi_pres_vector L433-434. If all embs are filtered, fall
            # through to substring below.
            if sg_n.shape != e_n.shape:
                continue
            sims.append(float(np.dot(sg_n, e_n)))
        if sims:
            return max(0.0, (max(sims) + 1.0) / 2.0)   # map [-1,1] → [0,1]
    # fallback: substring match on entity_names
    val = str(getattr(g, "value", "") or "").lower()
    if val and getattr(doc, "entity_names", None):
        return 1.0 if any(val in n.lower() or n.lower() in val for n in doc.entity_names) else 0.0
    return 0.0


def _time_match(g, doc) -> float:
    """1.0 if any doc.time_range overlaps (g.start, g.end); fractional overlap otherwise."""
    if not doc.time_ranges:
        return 0.0
    sg_start = _parse_iso_to_ts(getattr(g, "start", None))
    sg_end   = _parse_iso_to_ts(getattr(g, "end", None)) or sg_start
    if sg_start is None:
        return 0.0
    best = 0.0
    sg_span = max(1.0, (sg_end or sg_start) - sg_start)
    for d_start, d_end in doc.time_ranges:
        ov_start = max(sg_start, d_start)
        ov_end   = min(sg_end or sg_start, d_end)
        if ov_end >= ov_start:
            best = max(best, min(1.0, (ov_end - ov_start + 1.0) / sg_span))
    return float(best)


def _numeric_match(g, doc) -> float:
    """1.0 if doc has a numeric value within 5% of g.value; 0 otherwise."""
    if not doc.numeric_vals or getattr(g, "value", None) is None:
        return 0.0
    target = float(g.value)
    tol = max(0.05 * abs(target), 1e-6)
    return 1.0 if any(abs(float(v) - target) <= tol for v in doc.numeric_vals) else 0.0


def _geo_match(g, doc, sg_emb, embedding: bool = True) -> float:
    """Max cosine between sub-goal geo embedding and doc.geo_embs.

    Defensive: silently skip embs with dim mismatch (e.g. 8d GeoEncoder
    sub-goal vs 768d text-encoder doc fallback), then fall through to
    substring match on geo_names. Mirrors the check in _phi_pres_vector.
    """
    import numpy as np
    if embedding and doc.geo_embs and sg_emb is not None:
        sg = np.asarray(sg_emb, dtype=np.float32)
        sg_n = sg / (np.linalg.norm(sg) + 1e-9)
        sims = []
        for e in doc.geo_embs:
            e = np.asarray(e, dtype=np.float32)
            e_n = e / (np.linalg.norm(e) + 1e-9)
            if sg_n.shape != e_n.shape:
                continue
            sims.append(float(np.dot(sg_n, e_n)))
        if sims:
            return max(0.0, (max(sims) + 1.0) / 2.0)
    name = (getattr(g, "name", None) or "").lower()
    if name and getattr(doc, "geo_names", None):
        return 1.0 if any(name in n.lower() or n.lower() in name for n in doc.geo_names) else 0.0
    return 0.0


def _parse_iso_to_ts(s) -> "float | None":
    """ISO date string → unix timestamp (UTC). Returns None on failure."""
    if not s:
        return None
    import datetime as _dt
    try:
        if len(s) == 4 and s.isdigit():
            return _dt.datetime(int(s), 1, 1, tzinfo=_dt.timezone.utc).timestamp()
        if len(s) == 7:
            return _dt.datetime.strptime(s, "%Y-%m").replace(tzinfo=_dt.timezone.utc).timestamp()
        return _dt.datetime.fromisoformat(s).replace(tzinfo=_dt.timezone.utc).timestamp()
    except Exception:
        return None


def _phi_pres_vector(
    docs: list,
    sub_goals: list,
    sg_embeddings: "dict[int, np.ndarray] | None" = None,
    query_emb: "np.ndarray | None" = None,
    mode: str = "full",
) -> "np.ndarray":
    """(N,) array: fraction of sub-goals whose presence signal hits each doc.

    Modes (A3 ablation):
      "full"     — typed terms substring + SemanticSubGoal soft cosine (production)
      "no-pres"  — return zeros (degenerate to ω + φ_attr Pareto)

    Per sub-goal:
      - Typed (Entity/Time/Numeric/Geo): substring match of key term in doc.text
      - SemanticSubGoal: cosine(sg_emb, doc.embedding) thresholded at 0.5 (post
        [-1,1]→[0,1] mapping). Provides a soft "is this doc topically about
        the semantic intent?" signal when the query lacks typed sub-goals.
    """
    import numpy as np
    from ..decompose.schema import SemanticSubGoal

    N = len(docs)
    if mode == "no-pres":
        return np.zeros(N, dtype=np.float32)
    if not sub_goals:
        return np.ones(N, dtype=np.float32)

    sg_embeddings = sg_embeddings or {}
    typed_terms = _key_terms([g for g in sub_goals if not isinstance(g, SemanticSubGoal)])
    semantic_idxs = [k for k, g in enumerate(sub_goals) if isinstance(g, SemanticSubGoal)]

    # Number of signals we'll average over (terms + semantic sub-goals)
    n_signals = len(typed_terms) + len(semantic_idxs)
    if n_signals == 0:
        return np.ones(N, dtype=np.float32)

    out = np.zeros(N, dtype=np.float32)
    for i, doc in enumerate(docs):
        hits = 0.0
        text_lower = doc.text.lower()
        for t in typed_terms:
            if t in text_lower:
                hits += 1.0
        for k in semantic_idxs:
            sg_emb = sg_embeddings.get(k)
            if sg_emb is None or query_emb is None or doc.embedding is None:
                continue
            sg = np.asarray(sg_emb, dtype=np.float32)
            doc_e = np.asarray(doc.embedding, dtype=np.float32)
            sg_n = sg / (np.linalg.norm(sg) + 1e-9)
            d_n  = doc_e / (np.linalg.norm(doc_e) + 1e-9)
            if sg_n.shape != d_n.shape:
                continue
            sim01 = (float(np.dot(sg_n, d_n)) + 1.0) / 2.0
            hits += sim01   # soft contribution, not thresholded
        out[i] = hits / n_signals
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
