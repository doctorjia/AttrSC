# AttrSC Tier 2 τ(e, q) — v5 Adaptive Threshold Spec

> **Status:** Implementation spec  
> **Date:** 2026-06-10  
> **Supersedes:** `PerEntryOnlineLearner` (v4-revised §2.2 Strategy B)  
> **Design doc:** `docs/AttrSC_design_v4.md` §2.2 Strategy B (v5 section)

---

## 1. Motivation

The v4-revised adaptive threshold uses an online-learned per-entry logistic
model (`PerEntryOnlineLearner`). Diagnosis of the v6v2 experiment results
revealed two fundamental problems:

1. **Data sparsity**: median 3.8 test queries per entry (CRAG balanced). 86%
   of entries never accumulate ≥8 observations, so the per-entry model never
   fires. The population fallback threshold τ_pop=0.925 (frozen post-warmup,
   8.5pp above static 0.85) causes 161 paraphrase regressions.

2. **Wrong signal**: φ_attr is not a reliable discriminator between
   paraphrases and high-cos hard negatives (they have similar φ_attr values).
   The φ-conditional clip experiment (Attempt 6) confirmed this: EHR dropped
   from 0.1237 to 0.0870.

The root cause of the 104 static FPs in the CRAG high-cos HN stratum is not
about cosine precision — it is about **domain/temporal volatility**:
- 84/104 have no explicit time keywords but are implicitly time-sensitive
  (stock price, dividend yield, market cap, "current X")
- 20/104 have relative time words that Tier 1 didn't catch

The v5 solution: replace online learning with a **closed-form τ(e, q)**
that raises the cosine bar when the entry's domain is volatile and the query
lacks explicit temporal anchoring. No training data, no warmup calibration,
no data sparsity problem.

---

## 2. Theoretical Foundation

### 2.1 Explicit / Implicit Subgoal Taxonomy

From the NLP temporal expression literature (TempEval-3, ISO-TimeML), we
adopt a **complete binary partition** of subgoal types:

**Explicit subgoals**: attributes whose values are directly readable from the
query surface form. A cache lookup can compare them deterministically.

**Implicit subgoals**: attributes whose answer stability depends on domain
knowledge (temporal volatility, update frequency), not surface form.

| SubGoal type | Class | Reasoning |
|---|---|---|
| `TimeSubGoal` with absolute date | Explicit | Calendar-anchored; can compare directly |
| `EntitySubGoal` | Explicit | Named entity is surface-verifiable |
| `NumericSubGoal` with concrete value | Explicit | Numeric value is surface-verifiable |
| `GeoSubGoal` | Explicit | Geo name is surface-verifiable |
| `TimeSubGoal` with deictic/relative reference | Implicit | "latest", "current", "now" — requires domain resolution |
| `NumericSubGoal` without concrete value (asking for a value) | Implicit | Query seeks the value; domain determines if it's stable |
| `SemanticSubGoal` | Implicit | Domain-dependent stability |
| `RawSubGoal` | Implicit | Unknown domain; conservative default |

This taxonomy is **complete**: the union covers all six SubGoal types in the
AttrSC schema.

### 2.2 Claim

AttrSC's core claim over pure-cosine caches is: **"semantics alone is
insufficient"**. The v5 τ function makes this claim formally expressible:

- For entries with low domain volatility (encyclopedic facts), τ ≈ τ_base —
  semantics is sufficient.
- For entries with high domain volatility (financial, time-sensitive) and
  queries without explicit anchoring, τ is raised — semantics is insufficient
  and an additional bar must be cleared.

---

## 3. τ(e, q) Formula

```
τ(e, q) = clip(τ_base + α · Ψ_exp(e, q) + β · V(e) · (1 − A_exp(q)),
               τ_min, τ_max)
```

**Parameters (defaults):**

| Param | Default | Meaning |
|---|---|---|
| `τ_base` | 0.85 | Static threshold (same as AttrSC-static) |
| `α` | 0.07 | Weight on explicit conflict signal |
| `β` | 0.07 | Weight on implicit volatility signal |
| `τ_min` | 0.75 | Lower clip (prevents degenerate low thresholds) |
| `τ_max` | 0.97 | Upper clip (prevents total recall collapse) |

### 3.1 Ψ_exp(e, q) — Explicit Conflict Score ∈ [0, 1]

Measures attribute-level disagreement between `q` and `e` on explicit types:

```
Ψ_exp(e, q) = (1 / |T_exp|) · Σ_{t ∈ T_exp}  𝟙[conflict_t(q, e)]
```

`T_exp = {Time_abs, Entity, Numeric_val, Geo}`, so `|T_exp| = 4`.

`conflict_t(q, e) = 1` when:
- **Time_abs**: both q and e have a `TimeSubGoal` with an absolute year AND
  the years differ.
- **Entity**: both q and e have an `EntitySubGoal` AND the entity values
  are different (case-insensitive comparison; ≥90 RapidFuzz WRatio counts as
  same).
- **Numeric_val**: both q and e have a `NumericSubGoal` with a concrete value
  AND `|q_val − e_val| / max(|e_val|, 1) > 0.10`.
- **Geo**: both q and e have a `GeoSubGoal` AND geo names are different
  (same fuzzy threshold as Entity).

If either q or e lacks a subgoal of type t, `conflict_t = 0` (no opinion →
defer to cosine). This is consistent with Tier 1's "skip if no bucket" rule.

**Implementation:** `_explicit_conflict_score(entry, sub_goals)` in
`attrhc/cache/tau_v5.py`.

### 3.2 V(e) — Domain Volatility of Entry e ∈ [0, 1]

Captures how quickly the correct answer for entry `e`'s topic changes over
time. Derived from the temporal knowledge graph literature's fact volatility
taxonomy.

```
V(e) = max_{s ∈ subgoals(e)} v(s)
```

| Subgoal type | v(s) | Basis |
|---|---|---|
| `NumericSubGoal` + financial domain† | 0.8 | Stock price, market cap, yield — daily updates |
| `TimeSubGoal` (deictic) | 0.6 | "Latest", "current" explicit in entry query |
| `EntitySubGoal` (PERSON / role) | 0.5 | CEO, president, manager — months-scale change |
| `EntitySubGoal` (ORG / PRODUCT) | 0.3 | Organizations change slowly |
| `GeoSubGoal` | 0.1 | Geographic facts near-permanent |
| `SemanticSubGoal` | 0.1 | Encyclopedic definitions stable |
| `RawSubGoal` | 0.2 | Unknown domain, conservative |
| `NumericSubGoal` (non-financial) | 0.4 | General numeric facts, moderate volatility |

† Financial domain detection: `entry.query` text contains any of
`{"stock", "price", "share", "market cap", "dividend", "yield", "revenue",
"earnings", "p/e", "index", "portfolio", "fund", "bond", "rate"}`.

**Implementation:** `_domain_volatility(entry)` in `attrhc/cache/tau_v5.py`.

### 3.3 A_exp(q) — Explicit Anchoring of Query q ∈ [0, 1]

Measures how much the query self-anchors its answer via explicit subgoal
types. A high A_exp means the query already specifies when/what/where it
wants; a low A_exp means the query depends on "current state" implicitly.

```
A_exp(q) = |{t ∈ T_exp : bucket_t(q) ≠ ∅}| / |T_exp|
```

where `T_exp = {Time_abs, Entity, Numeric_val, Geo}`.

- "What is Apple's stock price on Jan 3 2023?" → Entity + Time_abs → A_exp = 0.5
- "What is Apple's current stock price?" → Entity only → A_exp = 0.25
- "What is the current unemployment rate?" → no explicit anchors → A_exp = 0.0

**Implementation:** `_explicit_anchoring(sub_goals)` in `attrhc/cache/tau_v5.py`.

---

## 4. Files to Create / Modify

### 4.1 New: `attrhc/cache/tau_v5.py`

```python
"""Closed-form Tier 2 threshold τ(e, q) for AttrSC v5.

τ(e, q) = τ_base + α·Ψ_exp(e,q) + β·V(e)·(1-A_exp(q))

Three components:
  Ψ_exp(e, q)   — explicit attribute conflict score ∈ [0,1]
  V(e)          — domain volatility of entry e ∈ [0,1]
  A_exp(q)      — explicit anchoring of query q ∈ [0,1]
"""

_FINANCIAL_KEYWORDS = frozenset({
    "stock", "price", "share", "market cap", "dividend", "yield",
    "revenue", "earnings", "p/e", "index", "portfolio", "fund",
    "bond", "rate",
})

_VOLATILITY_TABLE = {
    # (subgoal_type_str, is_financial) -> v
    ("numeric", True):   0.8,
    ("time_deictic", _): 0.6,
    ("entity_person", _): 0.5,
    ("entity_org", _):   0.3,
    ("geo", _):          0.1,
    ("semantic", _):     0.1,
    ("raw", _):          0.2,
    ("numeric", False):  0.4,
}

TAU_BASE = 0.85
ALPHA    = 0.07
BETA     = 0.07
TAU_MIN  = 0.75
TAU_MAX  = 0.97

def _explicit_conflict_score(entry: CacheEntry, sub_goals: list[SubGoal]) -> float: ...
def _domain_volatility(entry: CacheEntry) -> float: ...
def _explicit_anchoring(sub_goals: list[SubGoal]) -> float: ...
def compute_tau_v5(entry, sub_goals, *, tau_base, alpha, beta, tau_min, tau_max) -> float: ...
```

### 4.2 New: `attrhc/cache/tier2_lookup_v5.py`

```python
@dataclass
class Tier2V5Result:
    state: LookupState
    entry: CacheEntry | None
    cos: float
    phi: float          # φ_attr (for logging / AEJ)
    phi_pres: float     # φ_pres (for logging)
    tau: float          # computed threshold
    psi_exp: float      # Ψ_exp component (diagnostic)
    v_e: float          # V(e) component (diagnostic)
    a_exp: float        # A_exp(q) component (diagnostic)
    evidence_ids: list[str]
    answer: str

def lookup_tier2_v5(
    cache: AttrSC,
    sub_goals: list[SubGoal],
    query_emb: np.ndarray,
    *,
    tau_base: float = 0.85,
    alpha: float = 0.07,
    beta: float = 0.07,
    tau_min: float = 0.75,
    tau_max: float = 0.97,
) -> Tier2V5Result: ...
```

### 4.3 Modify: `experiments/exp_v7_main.py`

- Add `"attrsc_adaptive_v5"` to `all_systems`
- Add `AttrSCAdaptiveV5Runner` (thin wrapper using `lookup_tier2_v5`)
- Add `evaluate_attrhc_v5` function
- Add `if "attrsc_adaptive_v5" in active:` block

### 4.4 Modify: `experiments/exp_msmarco_balanced.py`

- Same additions as exp_v7_main.py (for MS MARCO evaluation)

---

## 5. Acceptance Criteria

### 5.1 Unit Tests (`tests/test_tau_v5.py`)

- `_explicit_conflict_score`: returns 0.25 when one type conflicts (e.g. year mismatch)
- `_explicit_conflict_score`: returns 0.0 when no explicit subgoals conflict or are missing
- `_domain_volatility`: returns 0.8 for a cache entry with financial NumericSubGoal
- `_domain_volatility`: returns 0.1 for an encyclopedic SemanticSubGoal entry
- `_explicit_anchoring`: returns 0.5 for a query with Entity + TimeSubGoal
- `_explicit_anchoring`: returns 0.0 for a query with only SemanticSubGoal
- `compute_tau_v5`: returns 0.85 for encyclopedic paraphrase (all zero signals)
- `compute_tau_v5`: returns ~0.91 for financial entry + no-anchor query
- `compute_tau_v5`: clips correctly at τ_min=0.75 and τ_max=0.97

### 5.2 Integration Test

- `lookup_tier2_v5` returns `state=ALL` for a paraphrase query with
  cos=0.90 and encyclopedic entry (τ≈0.85 → HIT)
- `lookup_tier2_v5` returns `state=NONE` for a financial entry with
  cos=0.90 and no-anchor query (τ≈0.91 → MISS)

### 5.3 Experiment Acceptance (v7 main CRAG)

| Metric | Target |
|---|---|
| EHR | ≥ attrsc_static (0.1468) |
| Paraphrase hit rate | ≥ 0.96 (≈ static, no regression) |
| High-cos HN FP rate | < attrsc_static (0.615) — at least some of the 84 implicit-time FPs blocked |
| Hard neg FP | ≤ attrsc_static (0.109) |

---

## 6. Non-Goals

- No online learning, no per-entry model fitting, no warmup calibration
- No change to Tier 1 (hard gate) logic
- No change to AEJ — the τ(e,q) approach does not require AEJ verification
  (it is a static threshold, not an EXPLORE/EXPLOIT decision)
- α and β are fixed constants, not hyperparameters to tune per dataset
  (they can be re-fit offline if needed, but the formula is dataset-agnostic)
