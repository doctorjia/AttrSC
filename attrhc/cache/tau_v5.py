"""Closed-form Tier 2 threshold τ(e, q) for AttrSC v5.

τ(e, q) = clip(τ_base + α·Ψ_exp(e,q) + β·V(e)·(1−A_exp(q)) + γ·Ψ_struct(e,q),
               τ_min, τ_max)

Four components:
  Ψ_exp(e, q)    — explicit attribute conflict score ∈ [0,1]
                   Raises τ when entry and query disagree on a verifiable attribute
                   (year mismatch, entity mismatch, numeric value mismatch, geo mismatch).
  V(e)           — domain volatility of entry e ∈ [0,1]
                   High for financial/time-sensitive entries, low for encyclopedic.
  A_exp(q)       — explicit anchoring of query q ∈ [0,1]
                   High when query carries absolute date/entity/numeric/geo constraints.
                   Suppresses the implicit-volatility term when query is self-anchored.
  Ψ_struct(e, q) — structural (Op-class) conflict score ∈ {0, 1}
                   1 when entry.query_op and query's detected op are structurally
                   incompatible (e.g. entry is RANKING "first ever", query is plain
                   LOOKUP; or entry is LOOKUP but query is RANKING "most recent").
                   Explicit conflict: surface-verifiable from query tokens.

Theoretical grounding:
  Explicit/implicit taxonomy from TempEval-3 / ISO-TimeML (NLP temporal expression
  literature). V(e) values from temporal knowledge graph fact-volatility research.
  Ψ_struct grounded in query-type taxonomy (LOOKUP / RANKING / COMPARISON /
  AGGREGATION) standard in NLP question-answering literature.
  See docs/AttrSC_design_v5.md §2.2.2–2.2.3 for derivation and interpretation.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .entry import CacheEntry
    from ..decompose.schema import SubGoal

# ── Module-level constants ────────────────────────────────────────────────────

TAU_BASE: float = 0.85
ALPHA: float = 0.07
BETA: float = 0.07
GAMMA: float = 0.0    # Ψ_struct disabled: γ=0.06 hurt paraphrase recall without blocking hn FPs (cos>0.93)
TAU_MIN: float = 0.75
TAU_MAX: float = 0.97

# Financial-domain keywords for V(e) NumericSubGoal detection.
# Entry query containing ANY of these → volatility 0.8 (daily-update facts).
_FINANCIAL_KEYWORDS: frozenset[str] = frozenset({
    "stock", "price", "share", "market cap", "market capitalization",
    "dividend", "yield", "revenue", "earnings", "p/e", "pe ratio",
    "index", "portfolio", "fund", "bond", "rate", "interest rate",
    "inflation", "gdp", "currency", "exchange rate", "valuation",
    "quarterly", "annual report", "fiscal",
})

# ── Explicit conflict score ───────────────────────────────────────────────────

def _explicit_conflict_score(
    entry: "CacheEntry",
    sub_goals: "list[SubGoal]",
) -> float:
    """Ψ_exp(e, q): fraction of explicit types where entry and query conflict.

    T_exp = {Time_abs, Entity, Numeric_val, Geo}  →  denominator = 4.

    conflict_t = 1 iff BOTH entry and query have a subgoal of type t
    AND their values are incompatible. Missing bucket on either side → 0
    (no opinion → defer to cosine, consistent with Tier 1 skip-if-no-bucket).
    """
    from ..decompose.schema import EntitySubGoal, GeoSubGoal, NumericSubGoal, TimeSubGoal
    from attrhc.cache.attrhc import AttrType

    conflicts = 0
    checked = 0

    # ── Time_abs: absolute year conflict ─────────────────────────────────────
    q_years = _query_abs_years(sub_goals)
    e_years = _entry_abs_years(entry)
    if q_years and e_years:
        checked += 1
        if not (q_years & e_years):
            conflicts += 1

    # ── Entity conflict ───────────────────────────────────────────────────────
    q_entities = {g.value.lower().strip() for g in sub_goals if isinstance(g, EntitySubGoal) and g.value}
    e_entities = _entry_entity_texts(entry)
    if q_entities and e_entities:
        checked += 1
        if not _any_fuzzy_match(q_entities, e_entities):
            conflicts += 1

    # ── Numeric_val conflict: concrete value mismatch > 10% ──────────────────
    q_nums = [g.value for g in sub_goals if isinstance(g, NumericSubGoal)]
    e_nums = list(entry.numeric_vals)
    if q_nums and e_nums:
        checked += 1
        if not _any_numeric_match(q_nums, e_nums, rel_tol=0.10):
            conflicts += 1

    # ── Geo conflict ──────────────────────────────────────────────────────────
    q_geos = {g.name.lower().strip() for g in sub_goals if isinstance(g, GeoSubGoal) and g.name}
    e_geos = _entry_geo_texts(entry)
    if q_geos and e_geos:
        checked += 1
        if not _any_fuzzy_match(q_geos, e_geos):
            conflicts += 1

    # denominator is always 4 (|T_exp|), not just checked types — this keeps
    # the scale consistent regardless of how many types are present.
    return conflicts / 4.0


def _query_abs_years(sub_goals: "list[SubGoal]") -> set[int]:
    """Extract absolute years from TimeSubGoal.start fields."""
    from ..decompose.schema import TimeSubGoal
    years: set[int] = set()
    for g in sub_goals:
        if isinstance(g, TimeSubGoal) and g.start:
            try:
                year = int(str(g.start)[:4])
                if 1000 <= year <= 2100:
                    years.add(year)
            except (ValueError, TypeError):
                pass
    return years


def _entry_abs_years(entry: "CacheEntry") -> set[int]:
    """Extract absolute years from entry's time_ranges."""
    import time as _time
    import datetime
    years: set[int] = set()
    for ts_lo, ts_hi in entry.time_ranges:
        try:
            y = datetime.datetime.utcfromtimestamp(ts_lo).year
            if 1000 <= y <= 2100:
                years.add(y)
        except (OSError, ValueError, OverflowError):
            pass
    return years


def _entry_entity_texts(entry: "CacheEntry") -> set[str]:
    from attrhc.decompose.schema import AttrType
    bucket = entry.buckets.get(AttrType.ENTITY)
    if not bucket or not bucket.payloads:
        return set()
    return {p.raw_text.lower().strip() for p in bucket.payloads if p.raw_text}


def _entry_geo_texts(entry: "CacheEntry") -> set[str]:
    from attrhc.decompose.schema import AttrType
    bucket = entry.buckets.get(AttrType.GEO)
    if not bucket or not bucket.payloads:
        return set()
    return {p.raw_text.lower().strip() for p in bucket.payloads if p.raw_text}


def _any_fuzzy_match(set_a: set[str], set_b: set[str], threshold: int = 90) -> bool:
    """True if any pair (a, b) has RapidFuzz WRatio >= threshold."""
    try:
        from rapidfuzz.fuzz import WRatio
        for a in set_a:
            for b in set_b:
                if WRatio(a, b) >= threshold:
                    return True
    except ImportError:
        # Fallback: exact substring match
        for a in set_a:
            for b in set_b:
                if a in b or b in a:
                    return True
    return False


def _any_numeric_match(q_nums: list[float], e_nums: list[float], rel_tol: float = 0.10) -> bool:
    """True if any (q, e) pair is within rel_tol relative difference."""
    for qv in q_nums:
        for ev in e_nums:
            denom = max(abs(ev), 1.0)
            if abs(qv - ev) / denom <= rel_tol:
                return True
    return False


# ── Domain volatility ─────────────────────────────────────────────────────────

def _domain_volatility(entry: "CacheEntry") -> float:
    """V(e): max subgoal-level volatility score for entry e.

    Uses entry's subgoal buckets + query text for financial-domain detection.
    """
    from attrhc.decompose.schema import AttrType

    query_lower = entry.query.lower()
    is_financial = any(kw in query_lower for kw in _FINANCIAL_KEYWORDS)

    v_max = 0.0

    # NumericSubGoal: financial vs general
    if entry.buckets.get(AttrType.NUMERIC) and entry.buckets[AttrType.NUMERIC].payloads:
        v = 0.8 if is_financial else 0.4
        v_max = max(v_max, v)

    # TimeSubGoal: deictic markers in entry query
    if entry.buckets.get(AttrType.TIME) and entry.buckets[AttrType.TIME].payloads:
        deictic_kws = {"current", "latest", "recent", "now", "today", "this week",
                       "this month", "this year", "ongoing", "live", "real-time"}
        if any(kw in query_lower for kw in deictic_kws):
            v_max = max(v_max, 0.6)
        # Time bucket present but not deictic → time-anchored fact (lower volatility)

    # EntitySubGoal: person/role vs org
    entity_bucket = entry.buckets.get(AttrType.ENTITY)
    if entity_bucket and entity_bucket.payloads:
        person_kws = {"ceo", "president", "director", "chief", "manager", "officer",
                      "founder", "chairman", "secretary", "minister", "governor",
                      "who is", "who was", "current"}
        if any(kw in query_lower for kw in person_kws):
            v_max = max(v_max, 0.5)
        else:
            v_max = max(v_max, 0.3)

    # GeoSubGoal: near-permanent
    if entry.buckets.get(AttrType.GEO) and entry.buckets[AttrType.GEO].payloads:
        v_max = max(v_max, 0.1)

    # SemanticSubGoal / no typed buckets: encyclopedic
    from attrhc.decompose.schema import AttrType as AT
    has_typed = any(
        entry.buckets.get(t) and entry.buckets[t].payloads
        for t in (AT.ENTITY, AT.TIME, AT.NUMERIC, AT.GEO)
    )
    if not has_typed:
        v_max = max(v_max, 0.1)

    return float(v_max)


# ── Explicit anchoring ────────────────────────────────────────────────────────

def _explicit_anchoring(sub_goals: "list[SubGoal]") -> float:
    """A_exp(q): fraction of T_exp types that query q carries.

    T_exp = {Time_abs, Entity, Numeric_val, Geo} → denominator = 4.
    """
    from ..decompose.schema import EntitySubGoal, GeoSubGoal, NumericSubGoal, TimeSubGoal
    covered = 0

    has_time_abs = any(
        isinstance(g, TimeSubGoal) and g.start and _is_absolute_year(g.start)
        for g in sub_goals
    )
    if has_time_abs:
        covered += 1

    if any(isinstance(g, EntitySubGoal) and g.value for g in sub_goals):
        covered += 1

    if any(isinstance(g, NumericSubGoal) for g in sub_goals):
        covered += 1

    if any(isinstance(g, GeoSubGoal) and g.name for g in sub_goals):
        covered += 1

    return covered / 4.0


def _is_absolute_year(date_str: str) -> bool:
    """True if date_str starts with a plausible 4-digit year (1000–2100)."""
    try:
        year = int(str(date_str)[:4])
        return 1000 <= year <= 2100
    except (ValueError, TypeError):
        return False


# ── Structural (Op-class) conflict ───────────────────────────────────────────

# Op classes that are mutually incompatible.  A query of one class served
# from an entry of another class is structurally wrong even if cosine is high.
#
# Incompatibility matrix (symmetric):
#   ranking  ↔ lookup      : "most recent X" cached as plain fact → wrong answer
#   ranking  ↔ aggregation : ranking asks for a single extreme; agg asks for a count
#   comparison ↔ lookup    : comparison asks for relative ordering; lookup is absolute
#
# lookup ↔ aggregation and comparison ↔ aggregation are NOT flagged — they
# occasionally overlap (e.g. "how many X have done Y best?" can be answered
# by a count that comes from a ranked list).
_INCOMPATIBLE_OPS: frozenset[frozenset[str]] = frozenset({
    frozenset({"ranking", "lookup"}),
    frozenset({"ranking", "aggregation"}),
    frozenset({"comparison", "lookup"}),
})


def _structural_conflict_score(entry: "CacheEntry", query: str) -> float:
    """Ψ_struct(e, q) ∈ {0, 1}: 1 iff entry.query_op and query's op are incompatible.

    Uses detect_query_op() for the query (fast regex, ~1µs).
    Entry op is read from entry.query_op (set at warmup inject time).
    """
    from ..decompose.rule_based import detect_query_op
    q_op = detect_query_op(query)
    e_op = getattr(entry, "query_op", "lookup")
    if frozenset({q_op, e_op}) in _INCOMPATIBLE_OPS:
        return 1.0
    return 0.0


# ── Main entry point ──────────────────────────────────────────────────────────

def compute_tau_v5(
    entry: "CacheEntry",
    sub_goals: "list[SubGoal]",
    query: str = "",
    *,
    tau_base: float = TAU_BASE,
    alpha: float = ALPHA,
    beta: float = BETA,
    gamma: float = GAMMA,
    tau_min: float = TAU_MIN,
    tau_max: float = TAU_MAX,
) -> tuple[float, float, float, float, float]:
    """Compute τ(e, q) and return (tau, psi_exp, v_e, a_exp, psi_struct).

    τ(e, q) = clip(τ_base + α·Ψ_exp + β·V(e)·(1−A_exp(q)) + γ·Ψ_struct, τ_min, τ_max)

    query: raw query string, used for Ψ_struct detection. If empty, Ψ_struct = 0.
    """
    psi_exp = _explicit_conflict_score(entry, sub_goals)
    v_e = _domain_volatility(entry)
    a_exp = _explicit_anchoring(sub_goals)
    psi_struct = _structural_conflict_score(entry, query) if query else 0.0

    raw = tau_base + alpha * psi_exp + beta * v_e * (1.0 - a_exp) + gamma * psi_struct
    tau = float(max(tau_min, min(tau_max, raw)))
    return tau, psi_exp, v_e, a_exp, psi_struct
