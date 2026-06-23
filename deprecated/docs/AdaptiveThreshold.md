# AttrHC Adaptive Threshold — Design Q&A

This document records clarifications on the two-tier cache lookup and adaptive threshold
mechanism in AttrHC, covering Tier 1 hard gate, Tier 2 logistic regression, the online
learning loop, and the AEJ correctness oracle.

---

## 1. Two-Tier Lookup Overview

```
Query q
  │
  ▼ Tier 1: _passes_hard_gate(entry, sub_goals)
  │   Hard constraint checks: entity / geo / time / numeric
  │   If query has entity sub-goals but entry entity_bucket is empty → reject
  │   If entity exists but fuzzy match fails → reject
  │   Pass → enter Tier 2
  │
  ▼ Tier 2: adaptive cosine threshold gate
      Among all Tier 1 survivors, pick the best_entry by cosine
      Compute three signals (ω, φ_attr, φ_pres)
      τ = learner.threshold(entry_id, φ_attr, φ_pres)
      ω ≥ τ → HIT; else → MISS → RAG
```

---

## 2. Three Signals

| Signal | Meaning | How computed |
|--------|---------|--------------|
| **ω** (omega) | Semantic similarity | `cosine(query_emb, entry.query_emb)` |
| **φ_attr** | Attribute type coverage | Fraction of sub-goals for which the entry has a matching bucket |
| **φ_pres** | Key-term presence | Fraction of sub-goal key-terms appearing in the entry's query text |

---

## 3. Per-Entry Logistic Regression Model

**Model form:**
```
P(correct | x) = σ(γ₁·ω + γ₂·φ_attr + γ₃·φ_pres + β)
```

**Effective threshold conditioned on current φ values:**
```
τ(φ_attr, φ_pres) = [logit(1−δ) − β − γ₂·φ_attr − γ₃·φ_pres] / γ₁  +  CI_margin

CI_margin = 1.96 / (γ₁ × √n)     (95% confidence upper bound)
τ is clipped to [0.50, 0.99]
```

Where δ=0.05 (default), meaning a HIT is allowed only when P(correct) ≥ 95%.

**Intuitive effect:**
- High φ_attr (strong attribute match) → denominator term larger → τ lower → easier to HIT
- Low φ_attr (weak attribute match) → τ higher → stricter cosine requirement → more likely to MISS

---

## 4. What Is an Observation?

After each Tier 2 decision, `learner.update()` is called with one observation:

```python
learner.update(entry_id, features=(ω, φ_attr, φ_pres), correct=True/False)
```

One observation = **3-dimensional feature vector + binary label**:

```
x = (ω, φ_attr, φ_pres)   ← signal values for this query against this entry
y = 1 or 0                 ← whether the cache hit was correct (AEJ or phi-gate verdict)
```

Observations are stored per entry in a sliding window:

```python
self._data: dict[str, list[tuple[Features, int]]] = {}
# entry_id → [(x₁,y₁), (x₂,y₂), ...]  capped at 100 most recent
```

---

## 5. What Is Refit?

**Not SGD incremental update.** After every few new observations, the full history buffer
for that entry is used to **batch re-fit** a logistic regression from scratch:

```python
def _refit(self, entry_id):
    X      = np.array([list(f) for f, _ in data])   # shape (n, 3)
    labels = np.array([c for _, c in data])          # shape (n,)

    lr = LogisticRegression(solver="lbfgs", max_iter=300, C=1e4)
    lr.fit(X, labels)

    # Extract coefficients and store
    self._coefs[entry_id] = (γ₁, γ₂, γ₃, β, n)
```

After refit, the next call to `threshold(entry_id, φ_attr, φ_pres)` uses the new
coefficients to recompute τ.

**Trigger condition** (inside `update()`):

```python
if n >= 8 and pending >= 3:
    self._refit(entry_id)
```

| Condition | Parameter | Rationale |
|-----------|-----------|-----------|
| `n >= 8` (`_N_MIN_FIT`) | At least 8 observations | Ensures both positive and negative samples exist for logistic to converge |
| `pending >= 3` (`_N_REFIT_EVERY`) | 3 new obs since last refit | Amortises sklearn fit cost |

---

## 6. Where Does Training Happen — Full Timeline

```
Query q arrives
    │
    ▼
lookup_tier2_adaptive()
    compute (ω, φ_attr, φ_pres)
    τ = learner.threshold(entry_id, φ_attr, φ_pres)   ← current coefficients
    ω ≥ τ ?
    │              │
   HIT            MISS
    │              │
    │              ├─ low φ → label = False  (no RAG needed)
    │              └─ mid φ → RAG + AEJ → label = True/False
    │
    ▼
learner.update(entry_id, (ω, φ_attr, φ_pres), label)
    → append to buffer
    → if n≥8 and pending≥3 → _refit()
         → sklearn.LogisticRegression.fit(X, labels)
         → update γ₁, γ₂, γ₃, β
         → next threshold() call uses new coefficients
```

---

## 7. How Labels (correct=True/False) Are Generated

Three paths depending on the outcome and φ signal strength:

```
HIT (ω ≥ τ)
  └─ if φ_attr ≥ 0.4 AND φ_pres ≥ 0.3
       → emit (features, correct=True)     ← phi-gated pseudo-positive (no RAG)
     else → emit nothing (uncertain)

MISS (ω < τ)
  ├─ if φ_attr < 0.2 OR φ_pres < 0.2
  │    → emit (features, correct=False)    ← instant negative (skip AEJ)
  │
  └─ ambiguous φ range
       → RAG + LLM → AEJ judges grounding
       → emit (features, correct=AEJ result)   ← most expensive but most accurate
```

This design ensures every entry accumulates both positive and negative samples, even when
threshold=0.85 yields ~0% hard-neg hits — the learner still receives pseudo-positives from
paraphrase hits.

---

## 8. What Is AEJ?

**Attribute-Enhanced Judge** is a **zero-LLM correctness oracle** that replaces LLM-as-judge
(used in vCache) to generate training labels without extra API costs.

**Inputs:** `(cached_answer, retrieved_docs, sub_goals)`
**Output:** `(correct: bool, grounding_score: float)`

**Grounding score formula:**

```
grounding = 0.45 × entity_score
          + 0.30 × keyword_score
          + 0.25 × attribute_score

correct = (grounding >= 0.50)
```

| Component | Method | Checks |
|-----------|--------|--------|
| **entity_score** | spaCy NER on cached_answer; rapidfuzz WRatio ≥ 85 against doc entities | Are key named entities in the answer supported by retrieved docs? |
| **keyword_score** | spaCy noun chunks; partial_ratio ≥ 80 against doc keywords | Are key noun phrases grounded in docs? |
| **attribute_score** | For each sub_goal, check typed value (year / number / entity name) appears in both answer and doc_text | Are structured attribute values consistent? |

**vs. vCache LLM-as-Judge:** vCache calls an LLM to verify each cache hit during online
learning, incurring token cost on every observation. AEJ uses spaCy + rapidfuzz locally,
orders of magnitude faster with no API dependency.

---

## 9. Fallback Hierarchy (Cold-Start)

When a per-entry model is not yet fitted, threshold() falls back through three levels:

| Level | Condition | Threshold source |
|-------|-----------|-----------------|
| Per-entry model | n_obs ≥ 8 | Fitted γ₁,γ₂,γ₃,β for this entry |
| Population model | Any entry with data, pop model fitted (≥20 total obs) | γ fitted on all entries' observations combined |
| Hard fallback | Nothing fitted yet | `fallback_threshold` (default 0.85) |

**Warmup phase:** All 200 warmup entries are injected via `warmup_update()` (no refit
triggered). After injection, `fit_all_after_warmup()` batch-fits per-entry models for
entries with ≥8 obs, then fits the population model. Population threshold is reported as
τ(φ_attr=0.5, φ_pres=0.5) for reference.
