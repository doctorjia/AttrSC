# AttrSC — Attribute-aware Semantic Cache for LLM Systems

This repository implements *AttrSC: An Attribute-Aware Semantic Cache for
Efficient LLM Systems*. AttrSC is a data-management contribution for safe and
efficient reuse of complete LLM responses.

AttrSC uses two lookup tiers:

1. **Tier 1** — a typed hard gate (entity / time / numeric / geo / semantic /
   operation) rejects structurally incompatible entries before cosine
   similarity is evaluated.
2. **Tier 2** — a soft semantic threshold refines the survivors. The production
   threshold is the closed-form `tau(e, q)` from
   `attrhc.cache.tau_v5.compute_tau_v5`; per-entry online learners remain for
   ablation only.

The supported system boundary is the semantic cache. On MISS, AttrSC returns
control to its caller. The caller owns response generation, validation, tool
execution, and side effects.

## Source-of-truth design docs

| File | Topic |
|---|---|
| `docs/AttrSC_design_v5.md` | Main v5 cache design, two-tier lookup, system boundary, and API |
| `docs/cache_eviction_theory.md` | Lookup-aligned eviction |
| `docs/tier1-completeness-and-tier2-derivation.md` | Tier 1 scope and Tier 2 threshold derivation |

For every cache code change, update the relevant document. The version tracker
is at the top of `docs/AttrSC_design_v5.md`; the changelog is at the bottom.

- **Current Version:** 5 (2026-06-10)
- **Standalone cache scope:** 2026-08-17
- **Previous:** v4-revised (2026-06-05), v4, v2, P0

## Production code

| Module | Role |
|---|---|
| `attrhc.cache.AttrSC` | Top-level cache: `insert`, `lookup_two_tier`, `soft_lookup`, `evict`, persistence |
| `attrhc.cache.entry` | `CacheEntry`, `AttributeBucket`, and `AttrPayload` schema |
| `attrhc.cache.tau_v5` | Closed-form adaptive threshold |
| `attrhc.cache.tier2_lookup_v5` | Retained adaptive lookup wrapper; currently has an intentionally unresolved legacy helper import |
| `attrhc.cache.eviction` | Lookup-aligned capacity management |
| `attrhc.decompose.*` | Typed request decomposition |
| `attrhc.encoders.*` | Request and attribute encoders |
| `attrhc.llm.*` | Optional caller-side model clients used by examples or experiments |
| `attrhc.metrics.*` | Cache-decision and answer-quality metrics |
| `attrhc.config` | Cache and encoder configuration |

## Sub-goal schema

`attrhc/decompose/schema.py` defines `EntitySubGoal`, `TimeSubGoal`,
`NumericSubGoal`, `GeoSubGoal`, `SemanticSubGoal`, and `RawSubGoal`.
`RuleBasedDecomposer` combines spaCy NER with deterministic parsing.

spaCy is case-sensitive. Preserve original casing in warmup requests; lowercased
text can produce empty entity buckets and weaken the hard gate.

## Cache entry contract

A `CacheEntry` stores a query, complete response, query embedding, typed
attribute buckets, lookup and eviction statistics, confidence, priority, and
optional opaque provenance identifiers. AttrSC stores provenance identifiers
but does not resolve, validate, version, or delete the external objects they may
identify.

On MISS, the cache does not invoke another subsystem. An application may compute
a response through any mechanism and insert a new entry after applying its own
admission policy.

## Datasets and workloads

- **MS MARCO v2.1** is the primary public request workload. Build local
  `warmup.jsonl` and `test.jsonl` traces with
  `scripts/generate_msmarco_paraphrases.py` and `scripts/prepare_msmarco.py`.
- **CRAG Repeat v2** is a supplemental controlled stress test for paraphrases,
  hard negatives, and novel requests.
- Older CRAG and HotpotQA artifacts remain under `deprecated/` only when they
  do not depend on removed infrastructure.

Use these datasets to evaluate cache decisions: safe hits, false positives,
abstention, calls avoided, lookup latency, and capacity behavior.

## API surface

Lookup API:

- `AttrSC.lookup_two_tier(sub_goals, query_emb, *, cosine_threshold=0.85,
  test_content_tokens=None, noun_overlap_threshold=0.25,
  enabled_checks=None) -> LookupResult`
- `lookup_tier2_v5(cache, sub_goals, query_emb, query="", *,
  tau_base=0.85, alpha=0.07, beta=0.07, gamma=0.0,
  tau_min=0.75, tau_max=0.97, ...) -> Tier2V5Result`
- `compute_tau_v5(entry, sub_goals, query, *, tau_base, alpha, beta, gamma,
  tau_min, tau_max) -> (tau, psi_exp, v_e, a_exp, psi_struct)`

Diagnostics:

- `AttrSC.soft_lookup(decomp, query_emb, *, top_k=3, min_score=0.15,
  exclude_ids=None) -> list[(CacheEntry, float)]`

Ablations:

- `lookup_tier2_adaptive`, `PerEntryOnlineLearner`,
  `PerEntryOnlineLearnerV8`, `WarmupCalibrator`, and
  `AttributeEnhancedJudge` remain for controlled comparisons only.

Removed APIs must not be reintroduced:

- `AttrSC.lookup()` and `AttrSC.lookup_batch()`
- `AttrSC.lookup_three_signal()`
- `lookup_mode="three_signal"`

## Verification

Run focused cache-only tests:

```bash
python -m pytest tests/test_attrhc_two_tier.py \
  tests/test_answer_signature.py \
  tests/test_eviction.py -q
```

## Legacy integration boundary

Older retrieval, integrated application, experiment, baseline, script, and test
consumers remain in the tree where they provide useful historical context.
They intentionally retain unresolved imports and calls after the bundled
retrieval store was removed on 2026-08-17. Do not repair or redesign those
connections unless the user explicitly expands the task.

## Deprecation conventions

- Historical artifacts live in `deprecated/`; do not add new work there.
- Retained deprecated modules emit `DeprecationWarning` and point to a current
  cache replacement when one exists.
- The skyline and three-signal cache helpers are historical bulk-capacity or
  ablation code, not production lookup paths.
