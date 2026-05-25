"""Constraint-aware retrieval (CARA).

Replaces the keyword-presence binary φ in schema-guided retrieval with a
numerical constraint satisfaction score φ_meta drawn from the FactIndex.
For MAX/MIN/THRESHOLD queries the Pareto-optimal chunk set collapses from O(N)
(all chunks mention the attribute) to O(1) or O(k), cutting token cost by 70-87%.

Two retrieval modes
-------------------
1. ``retrieve_constrained`` — used when a ConstraintSpec is available.
   Computes φ_meta from the FactIndex and runs a skyline selection over
   (φ_meta, ω_semantic).

2. ``retrieve_fallback`` — used when no constraint is found (non-analytical
   queries) or when the index has insufficient coverage for an attribute.
   Delegates to standard semantic retrieval.

Constraint parsing
------------------
``parse_constraint_regex`` uses deterministic regex patterns to extract the
constraint from a query string — no LLM call needed.  Works for the dominant
query patterns in Loong financial comparisons (最高/最低/排序/以上/以下).
``parse_constraint_llm`` is an LLM-based fallback for ambiguous queries.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from attrhc.retrieval.content_db import ContentDB, Document
from attrhc.retrieval.fact_extractor import normalise_attribute
from attrhc.retrieval.fact_index import ConstraintSpec, FactIndex

log = logging.getLogger(__name__)


# ── Constraint parsing (regex) ────────────────────────────────────────────────

# Patterns for Chinese financial comparison queries
_ATTR_QUOTE = re.compile(r"['‘’“”《》【】「」「」『』《》【】](.+?)['‘’“”《》【】「」「」『』《》【】]")
_ATTR_BARE   = re.compile(r"(?:回答|的|是)['’]?([^'’\s，。？？]{2,20})['’]?(?:最高|最低|最大|最小|排序|在)")

_NUM_THRESHOLD = re.compile(
    r"(?P<num>[\d,，\.]+)\s*(?P<scale>亿|万)?\s*(?P<unit>元|CNY|USD|\$)?\s*(?P<op>以上|以下|以内|或以上|或以下|above|below|more than|less than)",
)
_PCT_THRESHOLD = re.compile(r"(?P<num>[\d\.]+)\s*%\s*(?P<op>以上|以下|above|below)")

# Lookup: "X的'attr'是多少" / "What is the attr of X"
_LOOKUP_ZH = re.compile(
    r"(?P<entity>[^\s，。？'\"「」]{2,20})[的之]'?(?P<attr>[^'？，。\n]{2,30})'?(?:是多少|是什么|为多少)",
    re.UNICODE,
)
_LOOKUP_EN = re.compile(
    r"[Ww]hat (?:is|are) the (?P<attr>[A-Za-z][A-Za-z\s]{2,40}) of (?P<entity>[A-Z][A-Za-z\s]{1,30})\??",
)

# Partition: "按'attr'分组：高（N亿以上）中（M亿以上）低"
_PARTITION_HEADER = re.compile(
    r"(?:按|按照)[^分]{0,20}分组|(?:categorize|group)\s+by",
    re.I | re.UNICODE,
)
_PARTITION_BUCKET = re.compile(
    r"(?P<label>[高中低A-Za-z一-鿿]{1,10})[（(（].*?(?P<num>[\d\.]+)\s*(?P<scale>亿|万)?\s*(?:以上|or above|and above)",
    re.UNICODE,
)

# Categorical: "按照'CatA''CatB'...对...进行分类"
# Note: quote character class uses literal Unicode quote chars to avoid bracket confusion
_CATEGORICAL_ZH = re.compile(
    r"按照((?:[''\"\"「」‘’“”][^''\"\"「」‘’“”\n]{2,50}[''\"\"「」‘’“”][\s，、]*){2,})",
    re.UNICODE,
)
_CAT_VALUE = re.compile(
    r"[''\"\"「」‘’“”]([^''\"\"「」‘’“”]{2,50})[''\"\"「」‘’“”]"
)


def _extract_attribute(query: str) -> str | None:
    """Pull the quoted or contextual attribute name from a query."""
    m = _ATTR_QUOTE.search(query)
    if m:
        return m.group(1).strip()
    m = _ATTR_BARE.search(query)
    if m:
        return m.group(1).strip()
    return None


def _parse_threshold(query: str) -> tuple[str, float] | None:
    """Return (op_str, value) for threshold constraints, or None."""
    m = _NUM_THRESHOLD.search(query)
    if m:
        num_str = m.group("num").replace(",", "").replace("，", "")
        try:
            val = float(num_str)
        except ValueError:
            return None
        scale_map = {"亿": 1e8, "万": 1e4, None: 1.0}
        val *= scale_map.get(m.group("scale"), 1.0)
        op_str_map = {"以上": ">=", "以内": "<=", "以下": "<=", "或以上": ">=", "或以下": "<=",
                      "above": ">=", "below": "<=", "more than": ">", "less than": "<"}
        op = op_str_map.get(m.group("op"), ">=")
        return op, val

    m = _PCT_THRESHOLD.search(query)
    if m:
        val = float(m.group("num"))
        op_str_map = {"以上": ">=", "以下": "<=", "above": ">=", "below": "<="}
        op = op_str_map.get(m.group("op"), ">=")
        return op, val

    return None


def parse_constraint_regex(query: str) -> ConstraintSpec | None:
    """Deterministic regex-based constraint parsing (no LLM needed).

    Covers the major Loong financial comparison patterns:
      最高/最低/最大/最小 → max/min
      递增/递减/按.*顺序  → rank_asc/rank_desc
      N 以上/以下         → >= / <=
      X的'attr'是多少    → lookup
      按'attr'分组        → partition
      按照'CatA''CatB'分类 → categorical
    Returns None for non-analytical queries.
    """
    # ── Early-exit patterns that do NOT require _extract_attribute ────────────

    # CATEGORICAL — classify documents by type labels (checked before attr extraction
    # because the query contains multiple quoted values that confuse _extract_attribute)
    m_cat = _CATEGORICAL_ZH.search(query)
    if m_cat:
        cats = _CAT_VALUE.findall(m_cat.group(0))
        if len(cats) >= 2:
            return ConstraintSpec(
                attribute="case_type",
                operator="categorical",
                target_categories=cats,
            )

    # PARTITION — multi-threshold bucketing (checked before THRESHOLD because the
    # bucket numbers like "10亿以上" would otherwise trigger threshold parsing)
    if _PARTITION_HEADER.search(query):
        attr_raw_p = _extract_attribute(query)
        if attr_raw_p:
            boundaries: list[tuple[str, float]] = []
            scale_map = {"亿": 1e8, "万": 1e4, None: 1.0}
            for m_b in _PARTITION_BUCKET.finditer(query):
                label = m_b.group("label").strip()
                val = float(m_b.group("num")) * scale_map.get(m_b.group("scale"), 1.0)
                boundaries.append((label, val))
            if boundaries:
                boundaries.sort(key=lambda x: -x[1])  # high→low
                boundaries.append(("其他", 0.0))
                return ConstraintSpec(
                    attribute=normalise_attribute(attr_raw_p),
                    operator="partition",
                    partition_boundaries=boundaries,
                )

    # LOOKUP (English) — no quoted attribute, uses its own regex to extract attr
    m_lu_en = _LOOKUP_EN.search(query)
    if m_lu_en:
        attr_en = normalise_attribute(m_lu_en.group("attr"))
        entity_en = m_lu_en.group("entity").strip()
        return ConstraintSpec(attribute=attr_en, operator="lookup", lookup_value=entity_en)

    # LOOKUP (Chinese) — "X的'attr'是多少" (must be before _extract_attribute since
    # these queries carry no quoted attribute and _extract_attribute returns None)
    m_lu_zh = _LOOKUP_ZH.search(query)
    if m_lu_zh:
        attr_zh = normalise_attribute(m_lu_zh.group("attr"))
        entity_zh = m_lu_zh.group("entity")
        return ConstraintSpec(attribute=attr_zh, operator="lookup", lookup_value=entity_zh)

    # ── From here on, require an identifiable attribute ───────────────────────
    attr_raw = _extract_attribute(query)
    if attr_raw is None:
        # No identifiable attribute → non-analytical, use semantic retrieval
        return None
    attr = normalise_attribute(attr_raw)

    q_lower = query.lower()  # noqa: F841  (kept for future use)

    # MAX/MIN
    if re.search(r"(最高|最大|highest|maximum|max)", query):
        return ConstraintSpec(attribute=attr, operator="max")
    if re.search(r"(最低|最小|lowest|minimum|min)", query):
        return ConstraintSpec(attribute=attr, operator="min")

    # RANK/SORT
    if re.search(r"(递增|升序|ascending|从小到大|lowest.*first)", query):
        return ConstraintSpec(attribute=attr, operator="rank_asc")
    if re.search(r"(递减|降序|descending|从大到小|highest.*first)", query):
        return ConstraintSpec(attribute=attr, operator="rank_desc")
    if re.search(r"(排序|排名|rank|sort|order|按.*顺序)", query):
        return ConstraintSpec(attribute=attr, operator="rank_asc")  # default asc

    # THRESHOLD
    thresh = _parse_threshold(query)
    if thresh is not None:
        op_str, val = thresh
        return ConstraintSpec(attribute=attr, operator=op_str, threshold=val)

    return None


_CONSTRAINT_SYSTEM = """\
You are a query constraint extractor.  Given a question about financial or legal documents,
identify if it asks to compare numeric values across multiple entities.

If yes, output a JSON with:
  attribute : the financial/legal metric being compared (in original language)
  operator  : one of "max", "min", ">=", ">", "<=", "<", "=", "rank_asc", "rank_desc"
  threshold : numeric threshold (only for >=, >, <=, <, = operators); 0 otherwise

If the question is not a numeric comparison (e.g. it asks for a specific fact, an explanation,
or involves only entities/categories), output {"operator": "none"}.

Output only valid JSON."""


def parse_constraint_llm(query: str, llm) -> ConstraintSpec | None:
    """LLM-based constraint extraction for ambiguous queries."""
    import json as _json
    try:
        resp = llm.generate(query, system=_CONSTRAINT_SYSTEM, json_mode=True)
        d = _json.loads(resp.text)
    except Exception as e:
        log.debug("LLM constraint parse failed: %s", e)
        return None

    op = d.get("operator", "none")
    if op == "none":
        return None
    attr_raw = d.get("attribute", "")
    if not attr_raw:
        return None
    attr = normalise_attribute(attr_raw)
    threshold = float(d.get("threshold", 0.0))
    return ConstraintSpec(attribute=attr, operator=op, threshold=threshold)


# ── Constraint-aware retriever ────────────────────────────────────────────────

class ConstraintRetriever:
    """CARA: Constraint-Aware Retrieval Augmentation.

    Parameters
    ----------
    db          : ContentDB holding all passage embeddings.
    text_enc    : Text encoder (``encode([str, ...]) → np.ndarray``).
    fact_index  : FactIndex with pre-extracted numerical facts.
    llm         : Optional LLM for constraint parsing fallback.
    min_coverage: Minimum fraction of the corpus that must have facts for an
                  attribute before we trust the index (avoids false precision
                  when extraction was incomplete).
    score_plateau_eps : Two φ_meta scores within this margin are treated equal
                  (prevents over-pruning due to floating-point noise).
    """

    def __init__(
        self,
        db: ContentDB,
        text_enc,
        fact_index: FactIndex,
        llm=None,
        min_coverage: float = 0.3,
        score_plateau_eps: float = 0.05,
    ) -> None:
        self.db = db
        self.text_enc = text_enc
        self.fact_index = fact_index
        self.llm = llm
        self.min_coverage = min_coverage
        self.score_plateau_eps = score_plateau_eps

    # ── helpers ───────────────────────────────────────────────────────────────

    def _encode(self, query: str):
        import numpy as np
        v = np.asarray(self.text_enc.encode([query])[0], dtype=np.float32)
        norm = float(np.linalg.norm(v))
        return v / (norm + 1e-9)

    def _semantic_scores(self, q_vec) -> dict[str, float]:
        """Return {doc_id: cosine_similarity} for all docs in DB."""
        import numpy as np
        hits = self.db.search(q_vec, top_k=len(self.db))
        return {doc.doc_id: score for doc, score in hits}

    def _sufficient_coverage(self, attribute: str) -> bool:
        """True if enough distinct chunks have facts for this attribute."""
        facts = self.fact_index.facts_for_attribute(attribute)
        n_with_facts = len(set(f.chunk_id for f in facts))
        n_total = len(self.db)
        if n_total == 0:
            return False
        return (n_with_facts / n_total) >= self.min_coverage

    # ── Skyline selection ─────────────────────────────────────────────────────

    def _skyline(
        self,
        phi: dict[str, float],
        omega: dict[str, float],
        eps: float,
    ) -> list[str]:
        """Return Pareto-optimal doc_ids under (phi, omega) dominance.

        Chunk Ci dominates Cj if phi(i)>=phi(j) AND omega(i)>=omega(j) with
        at least one strict.  Score plateau: scores within ``eps`` are treated
        as equal so minor floating-point differences don't cause pruning.
        """
        ids = list(set(phi.keys()) | set(omega.keys()))
        result: list[str] = []
        for i, di in enumerate(ids):
            pi = phi.get(di, 0.5)
            oi = omega.get(di, 0.0)
            dominated = False
            for j, dj in enumerate(ids):
                if i == j:
                    continue
                pj = phi.get(dj, 0.5)
                oj = omega.get(dj, 0.0)
                # dj dominates di if dj >= di on both dims, strict on at least one
                pi_le = pi <= pj + eps
                oi_le = oi <= oj + eps
                pj_gt = pj > pi + eps
                oj_gt = oj > oi + eps
                if pi_le and oi_le and (pj_gt or oj_gt):
                    dominated = True
                    break
            if not dominated:
                result.append(di)
        return result

    # ── Public API ────────────────────────────────────────────────────────────

    def parse_constraint(self, query: str) -> ConstraintSpec | None:
        """Try regex parsing first; fall back to LLM if available."""
        spec = parse_constraint_regex(query)
        if spec is None and self.llm is not None:
            spec = parse_constraint_llm(query, self.llm)
        return spec

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        constraint: Optional[ConstraintSpec] = None,
    ) -> tuple[list[tuple[Document, float]], dict]:
        """Retrieve documents for a query, using constraint-aware scoring when possible.

        Three retrieval paths based on constraint operator:

        MAX/MIN  → Pareto skyline over (φ_meta, ω); Pareto set collapses to O(1).
        RANK     → Return all chunks sorted by attribute value from FactIndex.
                   Pareto pruning is NOT applied (ranking requires the full set).
        THRESHOLD→ Return all qualifying chunks directly from FactIndex.
                   Pareto pruning is NOT applied (all qualifying docs are needed).
        NONE     → Semantic fallback (standard dense retrieval).

        Returns
        -------
        hits : List of (Document, score) sorted by combined score.
        meta : Dict with keys: method, constraint_found, coverage_ok, n_pareto.
        """
        if constraint is None:
            constraint = self.parse_constraint(query)

        q_vec = self._encode(query)
        n_total = len(self.db)

        use_constraint = (
            constraint is not None
            and self._sufficient_coverage(constraint.attribute)
        )

        # ── Path 1: RANK — return all chunks sorted by fact value ─────────────
        if use_constraint and constraint.operator in ("rank_asc", "rank_desc"):
            ascending = constraint.operator == "rank_asc"
            ranked_facts = self.fact_index.query_rank(constraint.attribute, ascending)
            seen_rank: set[str] = set()
            hits = []
            for f in ranked_facts:
                if f.chunk_id in seen_rank:
                    continue
                doc = self.db.get(f.chunk_id)
                if doc:
                    hits.append((doc, 1.0 - len(hits) * 0.01))
                    seen_rank.add(f.chunk_id)
            # Append any DB docs absent from the fact index (unindexed fallback)
            omega = self._semantic_scores(q_vec)
            for doc_id, score in sorted(omega.items(), key=lambda x: -x[1]):
                if doc_id not in seen_rank:
                    doc = self.db.get(doc_id)
                    if doc:
                        hits.append((doc, score * 0.5))
                        seen_rank.add(doc_id)
            n_returned = len(hits)
            return hits[:top_k], {
                "method": "rank_by_value",
                "constraint_found": True, "coverage_ok": True,
                "n_total": n_total, "n_pareto": n_returned,
                "reduction_pct": 0.0,  # rank always needs full set
            }

        # ── Path 2: THRESHOLD — return all qualifying chunks ─────────────────
        if use_constraint and constraint.is_threshold():
            qualifying = self.fact_index.query_threshold(
                constraint.attribute, constraint.operator, constraint.threshold
            )
            hits: list[tuple[Document, float]] = []
            seen: set[str] = set()
            for f in qualifying:
                doc = self.db.get(f.chunk_id)
                if doc and f.chunk_id not in seen:
                    hits.append((doc, f.confidence))
                    seen.add(f.chunk_id)
            # Unresolved chunks (missing from index): include via semantic score
            # with lower priority to maintain recall at possible precision cost
            omega = self._semantic_scores(q_vec)
            unresolved = [
                (self.db.get(did), sc * 0.3)
                for did, sc in omega.items()
                if did not in seen and did not in {
                    f.chunk_id for f in self.fact_index.facts_for_attribute(constraint.attribute)
                }
                if self.db.get(did) is not None
            ]
            hits.extend(unresolved)
            n_qualified = len(seen)
            return hits[:top_k], {
                "method": "threshold_filter",
                "constraint_found": True, "coverage_ok": True,
                "n_total": n_total, "n_pareto": n_qualified,
                "reduction_pct": round(100.0 * (1.0 - n_qualified / max(1, n_total)), 1),
            }

        # ── Path 3: MAX/MIN — Pareto skyline collapses to O(1) ───────────────
        if use_constraint and constraint.operator in ("max", "min"):
            phi = {
                doc_id: self.fact_index.phi_meta(doc_id, constraint)
                for doc_id in self.db.doc_ids()
            }
            omega = self._semantic_scores(q_vec)
            pareto_ids = self._skyline(phi, omega, self.score_plateau_eps)
            scored = [
                (self.db.get(did), (phi.get(did, 0.5) + omega.get(did, 0.0)) / 2.0)
                for did in pareto_ids if self.db.get(did)
            ]
            scored.sort(key=lambda x: -x[1])
            return scored[:top_k], {
                "method": "constraint_skyline",
                "constraint_found": True, "coverage_ok": True,
                "n_total": n_total, "n_pareto": len(pareto_ids),
                "reduction_pct": round(100.0 * (1.0 - len(pareto_ids) / max(1, n_total)), 1),
            }

        # ── Path 5: LOOKUP — O(1) point query ────────────────────────────────
        if use_constraint and constraint.is_lookup():
            matching = self.fact_index.query_lookup(
                constraint.attribute, constraint.lookup_value
            )
            hits: list[tuple[Document, float]] = []
            seen: set[str] = set()
            for f in matching:
                doc = self.db.get(f.chunk_id)
                if doc and f.chunk_id not in seen:
                    hits.append((doc, f.confidence))
                    seen.add(f.chunk_id)
            n_returned = len(hits)
            reduction = round(100.0 * (1.0 - n_returned / max(1, n_total)), 1)
            return hits[:top_k], {
                "method": "lookup",
                "constraint_found": True, "coverage_ok": True,
                "n_total": n_total, "n_pareto": n_returned,
                "reduction_pct": reduction,
            }

        # ── Path 6: PARTITION — all chunks with bucket assignment ─────────────
        if use_constraint and constraint.is_partition():
            buckets = self.fact_index.query_partition(
                constraint.attribute, constraint.partition_boundaries
            )
            hits = []
            seen: set[str] = set()
            for label, facts in buckets.items():
                for f in facts:
                    doc = self.db.get(f.chunk_id)
                    if doc and f.chunk_id not in seen:
                        doc_with_label = Document(
                            doc_id=doc.doc_id,
                            text=doc.text,
                            metadata={**(doc.metadata or {}), "partition_label": label},
                        )
                        hits.append((doc_with_label, f.confidence))
                        seen.add(f.chunk_id)
            # append unindexed docs via semantic score
            omega = self._semantic_scores(q_vec)
            for doc_id, sc in sorted(omega.items(), key=lambda x: -x[1]):
                if doc_id not in seen:
                    doc = self.db.get(doc_id)
                    if doc:
                        hits.append((doc, sc * 0.5))
                        seen.add(doc_id)
            return hits[:top_k], {
                "method": "partition",
                "constraint_found": True, "coverage_ok": True,
                "n_total": n_total, "n_pareto": len(seen),
                "reduction_pct": 0.0,
            }

        # ── Path 7: CATEGORICAL — k representative chunks per category ────────
        if use_constraint and constraint.is_categorical():
            groups = self.fact_index.query_categorical(
                constraint.attribute, constraint.target_categories
            )
            hits = []
            seen: set[str] = set()
            for cat, facts in groups.items():
                for f in facts:
                    doc = self.db.get(f.chunk_id)
                    if doc and f.chunk_id not in seen:
                        hits.append((doc, f.confidence))
                        seen.add(f.chunk_id)
            n_returned = len(seen)
            reduction = round(100.0 * (1.0 - n_returned / max(1, n_total)), 1)
            return hits[:top_k], {
                "method": "categorical",
                "constraint_found": True, "coverage_ok": True,
                "n_total": n_total, "n_pareto": n_returned,
                "reduction_pct": reduction,
            }

        # ── Path 4: Semantic fallback ─────────────────────────────────────────
        omega = self._semantic_scores(q_vec)
        hits = [(self.db.get(did), sc) for did, sc in
                sorted(omega.items(), key=lambda x: -x[1])
                if self.db.get(did)]
        return hits[:top_k], {
            "method": "semantic_fallback",
            "constraint_found": constraint is not None,
            "coverage_ok": False,
            "n_total": n_total, "n_pareto": min(top_k, n_total),
            "reduction_pct": 0.0,
        }

    def retrieve_with_token_budget(
        self,
        query: str,
        token_budget: int,
        avg_tokens_per_chunk: int = 1000,
        constraint: Optional[ConstraintSpec] = None,
    ) -> tuple[list[tuple[Document, float]], dict]:
        """Retrieve as many Pareto-optimal chunks as fit within token_budget."""
        top_k = max(1, token_budget // avg_tokens_per_chunk)
        return self.retrieve(query, top_k=top_k, constraint=constraint)
