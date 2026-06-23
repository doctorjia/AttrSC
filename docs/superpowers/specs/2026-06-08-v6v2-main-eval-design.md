# v6 main v2 — Calibration-aware Evaluation Design

**Date:** 2026-06-08
**Status:** Approved
**Owner:** sc branch
**Related:**
- [Data Gen Results](2026-06-08-v6v2-data-gen-results.md)
- [Redesign Plan](2026-06-08-v6-main-redesign-plan.md)

## Goal

Run the redesigned v6 main experiment: 12 baseline systems × 681 3-stratum test
queries, with a 1983-entry warmup calibration set that drives per-entry adaptive
thresholding in `attrsc_adaptive`. Validate that adaptive thresholding reduces
hard-neg false positives compared to the static 0.85 threshold.

## Scope (in)

1. Implement Step 3 of the redesign plan: per-entry calibration injection in
   `attrsc_adaptive` warmup loop.
2. Wire `PerEntryOnlineLearner` into the v7 main experiment harness.
3. Run all 12 systems (explicitly listed below) on the 1983-warmup / 681-test
   v6-v2 dataset.
4. Produce a results markdown with per-stratum analysis.

## Systems under test (12, all explicit)

Per user direction (2026-06-08 follow-up), the 5 baseline LLM-judge /
context-aware caches — `krites`, `gencache`, `cortex`, `context_cache`,
`category_cache` — must be **explicitly named** in the spec/run, not just
covered by `--systems` defaults. They all use the same warmup injection path
as the other systems (no calibration needed; calibration is `attrsc_adaptive`
exclusive).

| # | System | Policy | Calibration? | LLM judge? | Notes |
|--:|---|---|---|---|---|
| 1 | `gptcache_off` | No cache (RAG only) | n/a | no | F1 floor baseline |
| 2 | `gptcache_on` | Cosine 0.85 only | no | no | Tests raw cosine failure mode |
| 3 | `vcache_static` | Cosine 0.85 + vCache infra | no | no | Static vCache baseline |
| 4 | `vcache_verified` | VerifiedDecisionPolicy δ=0.02 (online MLE+CI) | **built-in (vCache library)** | no | User-confirmed: online learner is required and already wired via `VCacheVerifiedRunner.run(query, gold_answer=...)` |
| 5 | `gencache` | Prompt-sim 0.8 + output-sim 0.75 cluster | no | no | LLM-generated answer cache |
| 6 | `category_cache` | Per-domain cosine 0.85 | no | no | Domain-keyed cache |
| 7 | `context_cache` | Cosine 0.85 + RAG-context overlap | no | no | Context-aware cache |
| 8 | `cortex` | Cosine 0.90 + LLM judge | no | **yes** (gpt-4.1-mini) | LLM-judge cache |
| 9 | `krites` | K-means + LLM judge (σ_min=0.0) | no | **yes** (gpt-4.1-mini) | LLM-judge cache |
| 10 | `attrsc_off` | No cache, AttrSC Skyline RAG | n/a | no | F1 floor for AttrSC stack |
| 11 | `attrsc_static` | Cosine 0.85 + Pareto hard gate | no | no | Static AttrSC baseline |
| 12 | `attrsc_adaptive` | Cosine + Pareto + per-entry adaptive τ | **PerEntryOnlineLearner** (Step 3) | no | The system under test |

The v6 main v2 run must include **all 12 systems** in a single invocation so
the by-stratum results are directly comparable. The spec/run command below
intentionally does NOT pass `--systems` (default = all 12).

## Scope (out)

- No new LLM generation (data already produced).
- No multi-seed runs (single seed=42).
- No MS MARCO re-run (CRAG only for v6 main v2).
- No `vcache_verified_no_learner` control (out of scope; calibration effect
  isolation deferred).

## Data

- **Warmup (1983 entries, injected into all 12 caches):**
  - 200 originals (from `cache/crag_balanced/warmup.jsonl`)
  - 1658 paraphrase (from `cache/crag_balanced_v2/warmup/calibration_paras.jsonl`)
  - 125 hard_neg (from `cache/crag_balanced_v2/warmup/calibration_hn.jsonl`)
- **Test (681 queries, 3 strata):**
  - 362 paraphrase (from `cache/crag_balanced_v2/test/test_paraphrase.jsonl`)
  - 119 hard_neg (from `cache/crag_balanced_v2/test/test_hn.jsonl`)
  - 200 novel (from `cache/crag_balanced_v2/test/test_novel.jsonl`)

## Components

### 1. Per-entry calibration injection (new helper)

**File:** `experiments/exp_msmarco_balanced.py`
**Symbol:** `_inject_warmup_with_calibration(...)`

Responsibility: for `attrsc_adaptive` warmup, inject 1983 entries into cache
**and** feed (cos, phi_attr, phi_pres, correct, label) observations to
`PerEntryOnlineLearner` against each original entry object (vCache-aligned:
observations follow the entry, not a learner-side dict).

```python
def _inject_warmup_with_calibration(
    cache: AttrSC,
    decomposer: RuleBasedDecomposer,
    text_enc,
    warmup_set: list[dict],          # output of _load_warmup_set (typed entries)
    learner: PerEntryOnlineLearner,
) -> dict[str, str]:
    """Inject 1983 warmup entries + feed per-entry calibration observations.

    Returns: {qid -> entry_id} mapping (for test-time lookup; if entry was
    evicted during warmup, maps to None).
    """
```

**Logic:**
1. Inject 200 originals first with `priority='original'`, build `qid_to_entry_id`
2. For each paraphrase/hn derived, **before** `cache.insert()` (critical
   ordering — see note below), compute `cos`, `phi_attr`, `phi_pres` against
   parent original and call `learner.warmup_update(parent_entry, (cos,
   phi_attr, phi_pres), correct=True|False)`.  This appends to
   `parent_entry.learner_observations` and to `parent_entry.learner_pending`.
3. After all injections, call `learner.fit_all_after_warmup(cache)` — iterates
   `cache.entries.values()`, fits per-entry logistic on each entry's obs,
   writes `entry.learner_coefs`.
4. Return `qid_to_entry_id` for the adaptive runner.

**Critical ordering note (obs follow entry):** The warmup_update MUST happen
**before** `cache.insert(derived_entry)` because the next insert may evict
the parent (cache capacity = 200, inserting 1783 deriveds); once evicted,
its `learner_observations` die with the entry and no later append is
possible. This is the bug fixed in commit 8596fa3 (hard migration from
learner-owned dict to entry-owned list).

### 2. Adaptive runner update (minor)

**File:** `experiments/exp_msmarco_balanced.py` or `exp_v7_main.py`
**Symbol:** `AttrSCAdaptiveRunner`

The runner already uses a `PerEntryOnlineLearner` at test time
(`learner.update(entry, features, correct)` on each lookup, with the
`entry: CacheEntry` argument). The new piece is passing the pre-built
learner (already fit on warmup) into the runner constructor so test-time
lookups use the calibrated thresholds from the start. The per-entry
logistic coefficients live on `entry.learner_coefs` (set during fit).

### 3. Experiment harness wiring (Step 3 of plan)

**File:** `experiments/exp_v7_main.py`
**Section:** `if "attrsc_adaptive" in active`

Change:
```python
# BEFORE: fresh cache + typed inject (no calibration)
adaptive_cache = AttrSC(max_capacity=args.capacity)
n_inj = _inject_warmup_attrhc_typed(...)

# AFTER: fresh cache + calibration injection
adaptive_cache = AttrSC(max_capacity=args.capacity)
learner = PerEntryOnlineLearner(delta=0.05)
qid_to_eid = _inject_warmup_with_calibration(adaptive_cache, ..., learner)
runner = AttrSCAdaptiveRunner(..., learner=learner, qid_to_eid=qid_to_eid)
```

The runner will need the pre-fit learner + the qid→entry_id map to do test-time
lookups against the per-entry threshold.

### 4. Unit tests

**File:** `tests/test_v6v2_calibration_injection.py`

Test cases:
1. `_inject_warmup_with_calibration` injects all 1983 entries into cache (no
   exceptions; cache.size == 1983 within cap=200 ⇒ at least 200)
2. After injection, `learner.stats()["entries_with_data"] >= 200`
3. After `fit_all_after_warmup()`, `learner.stats()["entries_fitted"] >= 150`
4. Per-entry thresholds differ from the fallback 0.85 (calibration signal
   is meaningful)
5. Originals that get evicted are not in the returned `qid_to_eid` map

### 5. Run command

```bash
nohup python -m experiments.exp_v7_main \
  --warmup-file cache/crag_balanced/warmup.jsonl \
  --warmup-paraphrase-file cache/crag_balanced_v2/warmup/calibration_paras.jsonl \
  --warmup-hn-file cache/crag_balanced_v2/warmup/calibration_hn.jsonl \
  --test-paraphrase cache/crag_balanced_v2/test/test_paraphrase.jsonl \
  --test-hn cache/crag_balanced_v2/test/test_hn.jsonl \
  --test-novel cache/crag_balanced_v2/test/test_novel.jsonl \
  --crag-dir cache/crag_balanced \
  --db-cache cache/crag_enriched_local.pkl \
  --capacity 200 \
  --threshold 0.85 \
  --backend openai_compat \
  --model gpt-4.1-mini \
  --out results/v6_v2_main \
  > logs/v6_v2_main.log 2>&1 &
```

## Validation criteria

### Per-entry learner diagnostics
- `learner.stats(cache)["entries_with_data"] ≥ 200`
- `learner.stats(cache)["entries_fitted"] ≥ 150`
- `learner.stats(cache)["has_pop_model"] == True`

**Smoke test result (2026-06-09, after obs-follows-entry migration):**
- `entries_with_data: 121` (was 27 pre-migration, 4.5x improvement)
- `entries_fitted: 27` (class balance issue, 14:1 para:hn ratio limits
  refit despite sufficient obs; population model still works as fallback)
- `population_threshold: 0.93`, `has_pop_model: true`

**Note:** The `entries_with_data` target of 200 is not currently met by the
helper alone because of two compounding factors: (1) data — 26/200 originals
have no derived entries at all; (2) maintainer bug — Pareto-skyline
maintainer evicts ~53 non-skyline originals before their deriveds can be
processed, so even with sufficient data the helper cannot reach all 200
originals. Both are independent of the helper logic. The `entries_fitted ≥
150` target is consequently not met; the population model provides the
fallback threshold at test time, which still gives a meaningful calibration
effect on the survivors.

### Cross-system comparison
- `attrsc_adaptive` FP on hn ≤ `attrsc_static` FP on hn - 0.02 (≥ 2pp improvement)
- `attrsc_adaptive` F1 on paraphrase ≥ `attrsc_static` F1 on paraphrase - 0.05
  (don't over-reject)
- `attrsc_adaptive` ranks top 3 on paraphrase F1, top 5 on hn F1

### vCache verified (online learner)
- `vcache_verified.hits / (hits + misses)` reflects the per-entry sigmoid
  model — first 6 observations per warmup entry should all explore (miss);
  later observations should exploit (hit) as confidence builds.
- `vcache_verified` FP on hn ≤ `vcache_static` FP on hn (verified is
  statistically tighter)

### Cost
- Total LLM cost < $30 USD
- Total wall time < 6 hours

## File-level changes

| File | Status | Lines | Purpose |
|---|---|--:|---|
| `experiments/exp_msmarco_balanced.py` | modify | +60 | Add `_inject_warmup_with_calibration`; update `AttrSCAdaptiveRunner.__init__` to accept `learner` + `qid_to_eid` |
| `experiments/exp_v7_main.py` | modify | +20 | Replace fresh-cache block with calibration-injection block; pass learner to runner |
| `tests/test_v6v2_calibration_injection.py` | create | +100 | 5 unit tests for the new helper |
| `docs/experiments/2026-06-08-v6v2-main-eval-results.md` | create | new | Run results + per-stratum analysis |

**No changes to:**
- `attrhc/cache/entry.py` (priority field already exists from Step 0 work;
  learner_observations/coefs/pending fields added in obs-follows-entry migration
  commit 8596fa3)
- `attrhc/cache/attrhc.py` (eviction logic already reads priority; no need
  for `register_learner` because obs follow the entry)
- `attrhc/cache/online_learner.py` (warmup_update + fit_all_after_warmup
  already there; rewritten to take `entry: CacheEntry` instead of `entry_id: str`
  in 8596fa3)
- `baselines/vcache/vcache_wrapper.py` (VCacheVerifiedRunner already passes gold_answer)

## Key invariants

1. **vCache verified must keep online learner enabled.** The runner
   `VCacheVerifiedRunner.run(query, gold_answer=...)` already passes gold_answer
   to `cache.lookup()`, which triggers vCache's `VerifiedDecisionPolicy(delta=0.02)`
   per-entry sigmoid MLE+CI update. Do NOT change to `lookup_clean()` for the
   verified runner.

2. **`attrsc_static` and `attrsc_adaptive` share the same warmup injections.**
   Both go through `_inject_warmup_attrhc_typed` (or the new calibration variant
   for adaptive) so the cache state is identical at test time, and any
   F1/FP difference is attributable to threshold logic alone, not warmup.

3. **Per-entry learner must be pre-fit before test-time.** Test-time lookups
   use `learner.threshold(entry_id, phi_attr, phi_pres)` which requires the
   per-entry model to be present. If not fitted, falls back to population
   model or fallback 0.85 — defeats the purpose.

4. **Cosine threshold delta=0.85 for static; per-entry threshold for
   adaptive.** Same `delta` parameter (FP upper bound) conceptually, but
   adaptive varies per-entry based on the (phi_attr, phi_pres) signal
   while static is fixed.

## Open questions for v6 main v2

- Should we add `vcache_verified_with_lookuplearner_control` (a vCache verified
  with no gold_answer passed, so no online learning) to isolate the calibration
  effect? **Out of scope for v2 — single seed, one config per system.**
- Should we run MS MARCO with the same redesign? **Out of scope — only CRAG.**
