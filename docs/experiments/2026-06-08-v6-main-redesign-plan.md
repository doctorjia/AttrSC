# v6 main Redesign Plan — Calibration-aware Warmup + 800 Test

**Date**: 2026-06-08
**Status**: Plan approved, Step 0 starting
**Owner**: sc branch

## Motivation

V7 main evaluation (2026-06-08 results) found 149 FPs in attrhc_static, 116 of which (77.9%)
are "same-entity, different-metric" cases where the LLM-generated hard neg (gen_v7_hn.py)
is too easily caught by cosine 0.85+ but the cached answer is factually wrong. v3 → v4
hard-gate evolution reduced FP from 76.2% → 54.6% but cannot break through 50% without
a fundamentally different signal: **per-entry adaptive threshold** that learns from
calibration observations.

This document specifies the data + code redesign for the next benchmark ("v6 main v2"
or "v6 calibration-aware") that:

1. Treats warmup cache as a **2400-entry calibration** set (200 original + 2000 paraphrase
   + 400 hard neg) instead of 200-entry
2. Injects paraphrase + hard neg into the cache uniformly across **all 12 baseline
   systems** so calibration effects are comparable
3. Sizes cache at **n=200** to force eviction policy into play (the key differentiator)
4. Runs **800 test queries** (400 paraphrase + 200 hn + 200 novel) with strict disjoint
   from warmup queries
5. Uses **gpt-5.5** to generate warmup + test queries (paraphrase quality directly drives
   calibration signal)

## Data scale + cost (locked)

| Phase | Type | Count | Model | Per-call cost | Subtotal |
|-------|------|------:|------|--------------:|---------:|
| Warmup | 200 original (gold) | 0 (existing) | – | $0 | $0 |
| Warmup | 10 paraphrase × 200 | 2000 | gpt-5.5 | $0.00395 | **$7.90** |
| Warmup | 2 hard neg × 200 | 400 | gpt-5.5 | $0.00485 | **$1.94** |
| Test | 400 paraphrase | 400 | gpt-5.5 | $0.00395 | **$1.58** |
| Test | 200 hard neg | 200 | gpt-5.5 | $0.00485 | **$0.97** |
| Test | 200 novel | 200 | gpt-5.5 | $0.00485 | **$0.97** |
| **TOTAL** | | **3200 calls** | | | **$13.36** |

**Budget**: $15 USD for LLM generation + ~$5-10 for gpt-4.1-mini test answer gen
**Total estimated cost**: $20-25 USD

## Data flow

```
                    ┌───────────────────────────────────────┐
                    │ 200 warmup originals (crag gold)       │
                    │ + 10 paraphrase/warmup (NEW)            │
                    │ + 2 hard neg/warmup (NEW)               │
                    │ = 2400 entries injected into cache     │
                    │   (cache budget n=200 → 2200 evictions) │
                    └───────────────────────────────────────┘
                                    │
                ┌───────────────────┴───────────────────┐
                ▼                                       ▼
   [12 systems, all of them]                [attrhc_adaptive only]
   warmup 2400 注入                          + per-entry calibration:
   (each system's own eviction)               10 positive + 2 negative obs/entry
                                              → PerEntryOnlineLearner fit γ₁,γ₂,γ₃,β

                                    │
                                    ▼
                    ┌───────────────────────────────────────┐
                    │ Test 800 (disjoint from warmup 2400)  │
                    │   400 paraphrase                       │
                    │   200 hard neg                         │
                    │   200 novel                            │
                    └───────────────────────────────────────┘
```

## Key design decisions (locked with user)

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Generator LLM | gpt-5.5 | Strongest paraphrase quality, calibration signal direct from paraphrase quality |
| Test size | 800 (400+200+200) | More robust per-stratum stats than v6's 700 |
| Cache budget n | 200 | Matches v6 capacity, forces eviction policy into play (key P1.1 differentiator) |
| Disjoint check | **Strict** (BGE cos < 0.85) | Avoid test contamination of warmup calibration signal |
| Calibration LLM | gpt-5.5 (no separate judge) | Single LLM for all generation; AEJ (zero-LLM) used at test time only |
| Test answer gen | gpt-4.1-mini (current) | Cost; matches v6 baseline for fair comparison |
| Calibration set split | 10 pos + 2 neg per entry | Above `_N_MIN_FIT=8` threshold; balanced pos/neg for logistic fit |

## File layout (new files in v2 dir)

```
cache/crag_balanced_v2/                    # New, doesn't overwrite crag_balanced/
├── warmup.jsonl                           # Existing 200 originals (verbatim copy)
├── calibration_paras.jsonl                # NEW 2000 entries (10/warmup)
├── calibration_hn.jsonl                   # NEW 400 entries (2/warmup)
├── test_paraphrase.jsonl                  # NEW 400 entries
├── test_hn.jsonl                          # NEW 200 entries
├── test_novel.jsonl                       # NEW 200 entries
└── strict_disjoint_check.json             # Audit log of BGE cos filter pass/fail
```

## Step-by-step plan

### Step 0 — Refactor warmup cache injection to support multi-type batch (1.5 h)

**Goal**: 12 systems uniformly accept `warmup_set: list[(Q, A, type)]` not just 200 originals.

**Changes**:

1. `experiments/exp_v7_main.py` `_load_warmup_pairs` → `_load_warmup_set` with type field
2. `experiments/_warmup_common.py` (NEW) `build_warmup_set()` — central dispatcher
3. Each baseline warmup loop extended:
   - `gptcache_inst.insert(q, a)` batch
   - `vcache_static_inst.insert(q, a)` batch
   - `vcache_verified_inst.insert(q, a)` batch
   - `attrhc_cache.insert(entry)` batch (use new `_inject_warmup_with_calibration` for adaptive)
4. `CacheConfig` adds `eviction_alpha` / `recency_weight` tunables
5. **Injection order**: originals first (200), then paraphrase (2000), then hn (400) — so
   eviction primarily drops derived queries first

**Risk**: cache n=200 may evict original questions under heavy load. Mitigation:
add `priority: 'original' | 'derived'` field to `CacheEntry`; eviction prefers to drop
`derived` over `original`.

### Step 1 — Refactor test set loader to 800 / 3-stratum (1 h)

**Changes**:

1. `crag_balanced_v2/` directory holds 3 test files (paraphrase / hn / novel)
2. `experiments/exp_v7_main.py` loads all 3, concatenates with type tag
3. `_aggregate_crag` already supports `by_type`; verify it handles 3 strata
4. v6-style `f1/hit/FP` per stratum summary

### Step 2 — LLM query generation (gpt-5.5)

#### 2a. Write `scripts/gen_v6_warmup_and_test.py` (1.5 h)

4 distinct prompt templates:

```python
_PARAPHRASE_SYSTEM = (
    "You generate strict paraphrases of a question that preserve the exact same "
    "answer. The paraphrase must NOT introduce new constraints, remove constraints, "
    "change entities, change dates, change numbers, or change the question's scope."
)

_PARAPHRASE_USER_TMPL = """\
Given this Q&A pair:
  Q: {q}
  A: {a}

Generate exactly {n} paraphrases of the question that:
1. Keep the EXACT same answer "{a}" (no new facts, no different entity)
2. Use different wording (synonyms, sentence restructuring)
3. Do NOT add or remove constraints (e.g. don't change 'first' to 'last')
4. Do NOT change entities, dates, numbers, locations

Output format: one paraphrase per line, just the question text.

Paraphrases:"""

_HN_SYSTEM = (
    "You create high-similarity variant questions whose correct answer is "
    "DIFFERENT from the input. These are used to stress-test semantic cache "
    "hard gates — variants must ask about a DIFFERENT specific fact (entity, "
    "date, number, location, ordinal)."
)

_HN_USER_TMPL = """\
Given this Q&A pair:
  Q: {q}
  A: {a}

Generate exactly {n} variants that:
1. Are about the SAME general topic (high semantic similarity, BGE cos > 0.85)
2. Ask about a DIFFERENT specific fact (different entity, year, number, geo, or other typed attribute)
3. The correct answer to each variant must be different from "{a}"
4. Use similar vocabulary and structure (avoid trivially low cosine)

Output format: one variant per line as "Q: <variant> | A: <correct answer>"

Variants:"""

_NOVEL_SYSTEM = "You generate 'novel' questions that are unrelated to the input topic."

_NOVEL_USER_TMPL = """\
Given this topic (Q: {q}):
Generate exactly {n} NOVEL questions that:
1. Are about a DIFFERENT topic entirely (different entity, different domain, different question type)
2. Have NOTHING to do with the input question
3. Have a clear factual answer

Output format: one per line as "Q: <variant> | A: <correct answer>"

Novel:"""
```

**Strict disjoint check** (post-LLM, BGE filter):

```python
from sentence_transformers import SentenceTransformer
import numpy as np

enc = SentenceTransformer("BAAI/bge-base-en-v1.5")

def is_disjoint(new_q: str, all_previous_qs: list[str], all_previous_embs: np.ndarray,
                threshold: float = 0.85) -> bool:
    """Return True iff new Q is BGE-cos < threshold with all previous Qs."""
    if not all_previous_qs:
        return True
    new_emb = enc.encode([new_q])[0]
    sims = (all_previous_embs @ new_emb) / (
        np.linalg.norm(all_previous_embs, axis=1) * np.linalg.norm(new_emb) + 1e-9
    )
    return sims.max() < threshold
```

#### 2b. Run generation (40-60 min wall)

`python -m scripts.gen_v6_warmup_and_test --model gpt-5.5 --rpm 60`

- Resume-friendly: skip done_qids per (warmup_qid, query_type)
- Disjoint check on every new Q vs all 4 prior sets (warmup_paras, warmup_hn, test_paras, test_hn)
- Reject + retry on disjoint failure (up to 3 attempts)
- Audit log: `strict_disjoint_check.json` with pass/fail per item

#### 2c. Quality check (30 min)

- Sample 50 generated queries (10 per set), human inspect
- Auto-stats: BGE cos distribution per set vs original; mean query length; answer uniqueness rate
- Reject set if any of: cos median < 0.5, > 30% duplicate Q, > 20% "i don't know" answers

### Step 3 — Per-entry calibration injection (1.5 h)

**Changes**:

1. `experiments/exp_msmarco_balanced.py` — refactor `_inject_warmup_attrhc` → split:
   - `_inject_warmup_entry(cache, q, a)` — inject one entry, return CacheEntry
   - `_feed_calibration_observation(learner, entry, q_test, a_test, correct)` — update learner
2. `experiments/exp_v7_main.py` `attrhc_adaptive` warmup section:
   - Init `PerEntryOnlineLearner` BEFORE warmup
   - Loop warmup: insert entry, then for each para/obs feed observation
   - After all loops, call `learner.fit_all_after_warmup()`
3. `attrhc/cache/entry.py` add `priority: Literal['original', 'derived']` field
4. `attrhc/cache/attrhc.py` eviction policy update: prefer to drop `derived` over `original`

```python
# New calibration-aware injection (sketch)
def _inject_warmup_with_calibration(
    cache: AttrHC,
    decomposer: RuleBasedDecomposer,
    text_enc,
    warmup_originals: list[QAExample],          # 200 originals
    paraphrase_obs: list[tuple[str, str, str]],  # [(warmup_qid, Q_para, A_gold), ...] 2000
    hn_obs: list[tuple[str, str, str]],          # [(warmup_qid, Q_hn, A_hn), ...] 400
    learner: PerEntryOnlineLearner,
) -> int:
    # Step 1: originals first
    for ex in warmup_originals:
        decomp = decomposer(ex.question)
        q_emb = text_enc.encode([ex.question])[0]
        entry = _build_attrhc_entry(ex.question, ex.answers[0], q_emb, decomp, text_enc,
                                    priority='original')
        cache.insert(entry)
    
    # Step 2: paraphrase observations (positive) + inject as derived entries
    for warmup_qid, q_para, a_gold in paraphrase_obs:
        decomp = decomposer(q_para)
        q_emb = text_enc.encode([q_para])[0]
        # Build a derived entry pointing back to original answer
        para_entry = _build_attrhc_entry(q_para, a_gold, q_emb, decomp, text_enc,
                                          confidence=0.85, priority='derived')
        cache.insert(para_entry)
        # Feed observation to the *original* entry (the one learner calibrates against)
        warmup_entry = _find_entry_by_qid(cache, warmup_qid)
        if warmup_entry is None:  # Original already evicted
            continue
        phi_a = cache._compute_phi_attr_score_for_query(warmup_entry, decomp.sub_goals)
        cos = _cosine(q_emb, warmup_entry.query_embedding)
        terms = _key_terms(decomp.sub_goals)
        phi_p = compute_phi_pres(warmup_entry, terms)
        learner.warmup_update_observation(
            warmup_entry.entry_id, (cos, phi_a, phi_p), correct=True, label="positive",
        )
    
    # Step 3: hn observations (negative) + inject as derived entries
    for warmup_qid, q_hn, a_hn in hn_obs:
        decomp = decomposer(q_hn)
        q_emb = text_enc.encode([q_hn])[0]
        hn_entry = _build_attrhc_entry(q_hn, a_hn, q_emb, decomp, text_enc,
                                       confidence=0.5, priority='derived')
        cache.insert(hn_entry)
        warmup_entry = _find_entry_by_qid(cache, warmup_qid)
        if warmup_entry is None:
            continue
        phi_a = cache._compute_phi_attr_score_for_query(warmup_entry, decomp.sub_goals)
        cos = _cosine(q_emb, warmup_entry.query_embedding)
        terms = _key_terms(decomp.sub_goals)
        phi_p = compute_phi_pres(warmup_entry, terms)
        learner.warmup_update_observation(
            warmup_entry.entry_id, (cos, phi_a, phi_p), correct=False, label="negative",
        )
    
    # Step 4: fit per-entry γ
    learner.fit_all_after_warmup()
    return cache.size
```

### Step 4 — Run v6 main v2 (2-3 h)

- 12 systems × 800 test queries
- AttrHC_adaptive uses fit learner
- Per-stratum summary: paraphrase / hn / novel each with hit_rate, f1, FP
- Wall time dominated by 800 test × ~3s LLM answer gen = 40 min

## Time budget (total)

| Step | Hours |
|------|------:|
| Step 0: warmup refactor | 1.5 |
| Step 1: test loader refactor | 1.0 |
| Step 2a: gen script | 1.5 |
| Step 2b: LLM generation | 1.0 (wall) |
| Step 2c: quality check | 0.5 |
| Step 3: calibration injection | 1.5 |
| Step 4: v6 main v2 run | 3.0 (wall) |
| **Total human coding** | **5.5 h** |
| **Total wall time** | **~5 h** |
| **Total cost (LLM)** | **~$20-25 USD** |

## Risk register

| Risk | Severity | Mitigation |
|------|----------|------------|
| gpt-5.5 refuses / quality low | Med | +10% buffer = 320 extra calls, $1.50 spare budget |
| Strict disjoint fails > 30% | High | Relax to 7-8 paraphrase/warmup; document in audit log |
| Originals evicted before calibration | Med | Add `priority: 'original'` field, eviction prefers 'derived' |
| Per-entry learner fit fails | Low | `_N_MIN_FIT=8` triggered by 10 obs; fall back to population |
| vCache-verified doesn't use calibration | Low | Document: vCache-verified uses online MLE+CI, calibration already implicit |
| Cost overrun (>$30) | Med | Switch to gpt-5 mid-run if budget exceeded |

## Validation criteria (v6 main v2 success looks like)

- **Per-entry threshold visible**: `PerEntryOnlineLearner.stats()` shows `entries_with_data ≥ 200, entries_fitted ≥ 150`
- **attrhc_adaptive vs attrhc_static**:
  - **Same cache hit count** (both share cache; static uses fixed 0.85, adaptive uses per-entry)
  - **adaptive F1 > static F1** on hn stratum by ≥ 2pp
  - **adaptive hit_rate ≥ static hit_rate - 5pp** (don't over-reject)
- **12-system ranking stable**: attrhc_adaptive in top 3 on paraphrase F1, top 5 on hn F1
- **Cost**: under $30 USD total

## Open questions for next iteration

1. Should we run **2 seeds** (gpt-5.5 stochasticity) and average? Cost: 2x
2. Should we add a **no-calibration control** (attrhc_adaptive_with_random_threshold) to isolate
   the calibration signal?
3. Should we also test **MS MARCO** with same redesign for cross-dataset generalization?

---
*Plan v1 — 2026-06-08. Save location: `docs/experiments/2026-06-08-v6-main-redesign-plan.md`*
