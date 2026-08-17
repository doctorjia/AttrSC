# AttrSC VLDB Revision Plan

**Basis:** PVLDB Paper 793 reviews and the current AttrSC repository  
**Goal:** Produce a defensible resubmission centered on safe, scalable reuse of complete LLM responses  
**Planning assumption:** No paper draft is available in this repository, so the paper section records reviewer opinions rather than proposing line-level edits.

## 1. Executive Assessment

The reviews are consistent on the core diagnosis. AttrSC addresses a relevant problem and the two-tier decision is understandable, but the current evidence supports only a narrow claim: typed compatibility improves cache decisions on the constructed CRAG Repeat v2 oracle-answer workload. It does not yet support broad end-to-end, deployment-safety, generality, scalability, or strict error-budget claims.

This is not primarily a presentation failure. The strongest blockers are:

1. **Unsafe generated-answer reuse.** The current Track B stream has F1 0.2459 and wrong-return probability 0.4596 overall. On 396 dynamic queries, F1 is 0.0780 and wrong-return probability is 0.5581.
2. **No freshness contract.** `CacheEntry` records creation and access times, but the serving path does not enforce expiry, source-version validity, evidence freshness, or revalidation.
3. **Unvalidated heuristics.** The gate mixes fuzzy entity checks, asymmetric empty-bucket policies, predicate rules, noun overlap, competition codes, WH types, antonyms, and structural operations. The predicate check is known to fail on common question syntax and can reject valid paraphrases, yet the code's default still enables all checks while promoted experiment configurations exclude C1.5.
4. **Overstated theory.** The error budget is calibrated from empirical estimates. Without a finite-sample upper bound and explicit distributional assumptions, it is an empirical target rather than a deployment guarantee.
5. **Weak external validity.** The primary workload contains LLM-generated paraphrases and single-attribute-swap negatives aligned with the proposed gate. There is no reported human answer-equivalence audit or natural query-stream study.
6. **Weak scale behavior.** The v5 lookup scans every cache entry. Existing measurements report p50 lookup latency of 13.4 ms at 1,000 entries, 123.0 ms at 10,000, and 1,227.4 ms at 100,000.
7. **Unclear novelty boundary.** Typed filtering followed by dense similarity is close to metadata-filtered or hybrid retrieval. The distinctive contribution must be stated and tested as a cache-serving policy for complete-answer reuse, not presented as a new general retrieval principle.
8. **Too many bundled claims.** Cache lookup, response generation, write-back admission, and eviction are presented together even though the strongest evidence concerns only cache lookup.

## 2. Recommended Contribution Boundary

The resubmission should make **safe query-level reuse of complete LLM
responses** the primary contribution and position AttrSC as a data-management
layer for LLM-system efficiency.

- Keep the typed compatibility decision, calibrated selective serving, freshness policy, and scalable cache-candidate lookup in the core method.
- Treat response generation and source access as caller-owned integrations.
- Restrict the supported query scope initially to factoid questions for which the system can extract a reliable structured intent. Unsupported, ambiguous, explanatory, procedural, and unresolved multi-hop questions should abstain and return control to the caller.
- Describe pair-dependent volatility thresholds as a heuristic baseline unless they are replaced by a statistically calibrated serving policy.
- State safety claims conditionally: under the declared calibration split, label definition, confidence level, and distributional assumptions.

This narrower boundary directly addresses the novelty, generality, formal-soundness, and end-to-end-evidence criticisms.

## 3. Method Revision Plan

### M0 - Freeze the serving contract and supported scope (P0, small)

Define one precise cache decision:

> Given a query, a cached response, optional provenance, and caller-supplied
> source state, return the response only when intent compatibility, freshness,
> and calibrated risk requirements all pass; otherwise abstain.

Tasks:

- Define supported query classes and explicit abstention cases.
- Separate four decisions in the API and logs: cache-candidate selection, compatibility, freshness, and final risk acceptance.
- Make complete-response reuse the core contribution; treat miss handling as an external application concern.
- Define the unit of correctness as answer equivalence for the current query and time, not merely query similarity.

Acceptance criteria:

- A short specification lists all supported and unsupported cases.
- Every cache hit has an auditable reason code for each decision stage.
- The system returns `MISS/ABSTAIN` for unsupported query forms rather than silently deferring to cosine similarity.

### M1 - Replace binary heuristics with a typed compatibility contract (P0, large)

Introduce a tri-state comparator result for every type:

```text
COMPATIBLE | INCOMPATIBLE | UNKNOWN
```

Tasks:

- Create a comparator registry for entity, time, numeric, geographic, predicate/relation, polarity, answer type, and structural operator checks.
- Give each comparator a versioned configuration, confidence, reason code, and explicit empty-side policy.
- Replace global “skip if empty” behavior with type-specific policies validated on held-out data:
  - missing explicit query constraint: normally `UNKNOWN`;
  - query constraint present but cache evidence absent: normally `INCOMPATIBLE` for safety-critical types;
  - extractor uncertainty: `UNKNOWN`, followed by calibrated abstention rather than unconditional pass.
- Separate noun-overlap and lexical heuristics from typed compatibility; treat them as soft risk features, not unqualified hard rules.
- Change the production default from “all checks” to an explicit, versioned set of validated checks. C1.5 must remain disabled until redesigned and shown to help.
- Add unit tests for every pair of present/missing/conflicting attributes and for case, alias, unit, and temporal-granularity variants.

Repository anchors:

- `attrhc/cache/attrhc.py`
- `attrhc/decompose/schema.py`
- `attrhc/decompose/rule_based.py`
- `tests/test_attrhc_two_tier.py`
- `tests/test_rule_based_decomposer.py`

Acceptance criteria:

- The side-empty policy is represented in code and tested, not described only in prose.
- No enabled production comparator has a negative EHR contribution or material paraphrase-recall regression on held-out validation data.
- Configuration and documentation agree on the exact promoted gate.

### M2 - Add relation, polarity, and answer-type semantics (P0, large)

The current attribute list does not reliably distinguish “directed” from “starred in,” affirmative from negated questions, or lookup from comparison and aggregation.

Tasks:

- Replace the fragile ROOT-verb predicate extraction with a structured intent frame:

```text
(subject entities, relation/predicate, arguments, polarity,
 answer type, operator, temporal scope)
```

- Use dependency patterns plus a lightweight semantic representation; retain a conservative `UNKNOWN` outcome when extraction is unreliable.
- Add explicit negation and answer-type compatibility.
- Handle multi-entity relations and simple compositional questions.
- For true multi-hop questions, either implement a validated relation-path representation or declare them unsupported and abstain.
- Remove the existing completeness claim unless the implemented scope and empirical coverage justify it.

Acceptance criteria:

- A manually audited challenge set covers predicate swaps, relation swaps, negation, answer-type changes, comparison, aggregation, ranking, and multi-hop cases.
- Each supported class meets predeclared compatibility precision and recall targets with confidence intervals.
- Unsupported multi-hop cases reliably abstain.

### M3 - Add answer validity, provenance, and freshness (P0, large)

Extend `CacheEntry` with serving-critical metadata:

- `source_ids` and source-version or content hashes;
- `answer_generated_at` and `evidence_observed_at`;
- `valid_until` or a TTL policy;
- volatility class and query time anchor;
- generator/model/configuration version;
- admission reason and validation status;
- invalidation/quarantine state.

Serving policy:

1. Reject expired entries or entries whose evidence version changed.
2. Treat deictic queries such as “current,” “latest,” and “next” as short-lived unless an explicit `as_of` time is compatible.
3. Revalidate high-volatility answers against current evidence before reuse, or abstain.
4. Prevent a low-quality generated answer from being recursively propagated through write-back.
5. Quarantine entries after contradictory feedback or detected source drift.

The existing answer-signature code can inform diagnostics, but it should not be promoted by itself as a freshness mechanism because textual attribute presence does not prove current correctness.

Acceptance criteria:

- Dynamic-query wrong-return probability is substantially below the current 0.5581 and meets a predeclared risk budget with an upper confidence bound.
- An intentionally updated source invalidates the old answer before it can be served.
- Streaming tests show no unbounded propagation from one bad generated answer.

### M4 - Replace the heuristic “guarantee” with calibrated selective prediction (P0, large)

Recommended approach:

- Retain the typed compatibility gate as a deterministic precondition.
- Fit or score residual risk using held-out, source-disjoint calibration data.
- For each candidate threshold or risk group, compute a one-sided finite-sample upper confidence bound on wrong-return probability, such as a Clopper-Pearson bound.
- Choose the highest-coverage operating point whose upper bound is below the requested budget.
- Back off to broader pooled groups or abstain when a domain/risk bin has insufficient calibration support.
- Record the calibration population, sample count, number of errors, bound, confidence level, and selected threshold in every experiment artifact.

The paper must not call this a universal guarantee. The guarantee is conditional on the stated label definition, calibration protocol, confidence level, and exchangeability or stationarity assumptions.

Acceptance criteria:

- Calibration and test examples are disjoint by source query and provenance.
- The selected operating point satisfies the predeclared upper bound on untouched test data.
- Coverage/EHR is compared against tuned global threshold, supervised risk model, and uncalibrated AttrSC at the same risk budget.
- When the budget cannot be certified, the system abstains rather than weakening the bound silently.

### M5 - Build indexed cache-candidate lookup (P0, large)

The current v5 path performs a full Python scan over `cache.entries`. Replace it with:

- inverted postings for normalized entities, geographic values, time buckets, numeric ranges, operators, and answer types;
- an ANN vector index over query embeddings;
- candidate intersection/union rules matching the compatibility contract;
- dynamic insert, delete, invalidation, and eviction updates;
- an exhaustive-scan reference implementation used as an oracle in tests.

Do not revive the deprecated PMI-based `PlanIndex`. Implement a new index whose only purpose is semantics-preserving candidate generation for the v5+ serving contract.

Acceptance criteria:

- Candidate recall against exhaustive lookup is at least 99.5% on the evaluation workload.
- Target p95 cache-decision latency is at most 100 ms at 100,000 entries on declared hardware, with a stretch target of 50 ms.
- Report p50/p95/p99 latency, throughput, memory, index-build time, and update cost.

### M6 - Make write-back admission evidence-based and failure-contained (P0, medium)

Tasks:

- Remove `write_back=all` from promoted configurations.
- Require answer-evidence support, provenance, freshness metadata, and an admission confidence threshold.
- Compare deterministic evidence checks, a small verifier, and an LLM judge as separate cost/quality choices.
- Add deduplication and contradiction detection before insertion.
- Apply probation to new generated entries: limited reuse until independently confirmed.
- Decouple admission from eviction so the evaluation can attribute gains and failures correctly.

Acceptance criteria:

- Track B reports admission precision and downstream propagation separately.
- A bad admitted answer cannot become a high-fanout cache entry without confirmation.
- Results include the cost of any verifier or judge; “no LLM judge” is claimed only for configurations that truly make no judge calls.

### M7 - Align implementation, documentation, and configuration (P0, medium)

Tasks:

- Resolve the current discrepancy between default “all checks” behavior and the promoted no-C1.5 configuration.
- Remove stale or contradictory design statements and deprecated behavior from the public path.
- Add a machine-readable method manifest to each run: code commit, enabled checks, thresholds, calibration artifact, encoder, cache policy, and dataset hashes.
- Test that reported configuration fields match the actual runtime path.

Acceptance criteria:

- One production entry point reproduces every promoted configuration.
- No result table combines runs with mismatched encoders, cache states, write-back policies, or enabled checks.

## 4. Experiment Revision Plan

### E0 - Pre-register protocols and metrics (P0, medium; depends on M0)

- Define raw hit rate, paraphrase hit rate, cache-decision precision, false-positive rate, wrong-return probability, EHR, EM, F1, LLM generation calls, verifier calls, and latency in one metrics specification.
- State denominators explicitly and add unit tests that recompute aggregate values from per-query rows.
- Separate cache-decision quality from downstream answer quality.
- Use source-level splits so paraphrases or negatives derived from the same source cannot cross calibration and test partitions.
- Freeze primary outcomes and acceptance thresholds before running final experiments.

### E1 - Establish practical prevalence and workload value (P0, large)

- Measure how often answer-equivalent repeat queries occur in at least one natural or operational LLM workload.
- Report repeat rate by time window, semantic-similarity band, domain, and answer-equivalence label.
- Quantify the attainable upper bound: percentage of requests for which correct answer reuse could actually avoid retrieval and generation.
- If real logs cannot be released, publish the extraction and labeling protocol plus aggregated statistics; use a public natural-query proxy for reproducibility.
- Narrow the paper's significance claim if the measured repeat rate is low or domain-specific.

### E2 - Add natural, multi-dataset evaluation (P0, large)

Run full cache-decision and end-to-end protocols on multiple domains, not motivation-only subsets:

- MS MARCO v2.1, promoted to the primary public local workload;
- CRAG Repeat v2, retained as a controlled stress test;
- HotpotQA, including multi-hop and abstention analysis;
- PopQA or Natural Questions for open-domain factoid behavior;
- at least one natural repeated-query or human-paraphrase workload;
- a temporal/dynamic workload with dated evidence snapshots.

For CRAG Repeat v2:

- deduplicate repeated generated queries;
- rebalance attribute-swap types;
- conduct a stratified human audit of paraphrase equivalence and hard-negative answer change;
- use two annotators plus adjudication and report agreement;
- report results both before and after excluding disputed labels.

### E3 - Run matched closest-method comparisons (P0, medium; depends on M5)

All baselines must use the same cache capacity, warmup entries, encoder, candidate pool, admission policy, query order, and calibration/test split.

Required cache-lookup baselines:

- dense cosine cache with tuned global threshold;
- ANN cosine cache;
- metadata-filtered dense cache lookup;
- self-query or structured-filter cache lookup;
- sparse+dense hybrid cache retrieval followed by the same acceptance threshold;
- supervised risk classifier;
- budget-calibrated global threshold;
- AttrSC compatibility only and AttrSC compatibility plus calibrated risk.

The existing metadata, hybrid, and self-query modules were built for a
different candidate type. Add matched **cache-candidate** versions rather than
treating their legacy behavior as equivalent to complete-response cache lookup.

### E4 - Rebuild Track A and Track B (P0, large; depends on M3, M4, and M6)

**Track A: oracle-answer cache decision**

- Disable generation and write-back.
- Measure the cache decision using gold answers.
- Report coverage-risk curves, EHR, wrong-return probability, and confidence bounds.
- Use Track A only to support claims about cache-decision quality.

**Track B: chronological end-to-end stream**

- Generate responses through a caller-owned application path and allow controlled write-back.
- Preserve chronological order and any caller-supplied source versions.
- Report early/middle/late stream behavior, error propagation, admission precision, invalidation, and dynamic/static strata.
- Compare no cache, cache without write-back, unverified write-back, verified write-back, freshness-aware write-back, and probationary admission.
- Include total token cost and verifier cost.

Promotion gate:

- Do not present an end-to-end deployment claim unless Track B improves efficiency while preserving response quality relative to the no-cache application and satisfies the declared wrong-return budget.

### E5 - Evaluate shift and recalibration correctly (P0, medium; depends on M4)

The existing leave-one-domain-out runs produce no hits because the target domain has no cache coverage. This measures coverage shift, not whether the threshold remains calibrated.

Create two separate protocols:

1. **Coverage shift:** target-domain entries are absent; measure abstention and fallback behavior.
2. **Calibration shift:** target-domain cache entries exist, but the risk calibrator is fit on other domains or earlier time periods; measure budget violations and recalibration needs.

Include domain transfer, temporal drift, encoder change, and query-mix change. Report pre-shift performance, post-shift performance, performance after recalibration, and calibration sample requirements.

### E6 - Expand robustness and side-empty tests (P0, medium; depends on M1 and M2)

Construct natural and controlled cases for:

- entity, time, numeric, and geographic mismatches;
- predicates, relations, negation, answer type, ranking, comparison, and aggregation;
- multiple simultaneous changes rather than only one swapped attribute;
- extractor false positives, false negatives, and both-side/one-side empty states;
- aliases, units, ranges, relative dates, and conflicting evidence;
- multi-hop questions and unsupported-query abstention.

Report both safety and paraphrase recall for each case. A gate that blocks negatives by also rejecting most valid paraphrases is not successful.

### E7 - Isolate every claimed component (P0/P1, medium)

Core ablations:

- each compatibility comparator incrementally and leave-one-out;
- binary versus tri-state empty handling;
- fixed threshold versus heuristic pair threshold versus calibrated selective serving;
- freshness off/on and each invalidation signal;
- exhaustive versus indexed candidate generation;
- write-back admission and probation;
- error propagation with and without quarantine.

Conditional ablations if eviction remains claimed:

- FIFO/LRU/LFU versus lookup-aligned eviction under identical admission and capacity;
- component overhead for decomposition, cache-candidate selection, compatibility, risk calculation, generation, verification, insertion, and eviction.

### E8 - Systems-scale evaluation (P0, medium; depends on M5)

- Test 1K, 10K, 100K, and 1M cache entries where feasible.
- Measure cache-decision p50/p95/p99, throughput, memory, build time, update latency, and concurrent read/write behavior.
- Run both hits and misses; the current scale test reports zero hits and therefore does not characterize hit-path cost.
- Compare indexed AttrSC with exhaustive AttrSC and matched ANN baselines.
- Report candidate recall so speed is not purchased by silently changing decisions.
- Declare hardware, software versions, warm/cold state, thread count, concurrency, and repetitions.

### E9 - Reproducibility and statistical quality (P0, medium)

- Run multiple seeds or bootstrap at the source-query level and report 95% confidence intervals.
- Publish human-audit samples, annotation instructions, agreement, and adjudicated labels.
- Release every dataset split that licensing permits, plus hashes and build scripts for non-redistributable data.
- Publish baseline references, exact configurations, hardware, environment lockfile, and one-command reproduction targets.
- Ensure the supplementary repository is public and accessible before submission.
- Correct the NeurIPS reference and add citations for GenCache, Cortex, Krites, and all matched baselines.

## 5. Paper - Summary of Reviewer Opinions Only

Because the draft is not present, no section-by-section paper rewrite is proposed here. The reviewers' opinions are:

- The paper addresses a relevant database and RAG systems problem, and the two-tier typed-filter-plus-similarity design is clear and auditable.
- The practical motivation is incomplete because the paper does not show how common answer-equivalent repeats are in real RAG traffic.
- The novelty appears incremental and insufficiently distinguished from metadata-filtered or hybrid retrieval.
- The supported query scope and deployer responsibilities are unclear; application-defined schemas, corpus enrichment, comparator design, and domain adaptation appear manual and under-specified.
- The method relies heavily on hardcoded heuristics, and the side-empty policy is both important and inadequately justified.
- The taxonomy does not convincingly cover predicates, relations, negation, reasoning structure, or multi-hop questions.
- The formalism overstates what is established. In particular, perfect-component theorems provide little practical insight, and empirical plug-in calibration does not imply a strict finite-sample deployment guarantee.
- The strongest results come from a custom synthetic workload designed around the checked attributes, using oracle answers and no test-time write-back.
- Full evaluation on additional datasets and realistic query streams is missing.
- Generated-answer streaming and dynamic-query results are poor, undermining broad system and deployment claims.
- Cached-answer freshness, evidence validity, and error propagation are not handled.
- Retrieval and eviction are not independently validated, and full component overhead is not reported.
- Linear lookup does not scale to large caches.
- Metric definitions and reporting are inconsistent, including the relationship among EHR, raw hit rate, LLM calls, EM, and false-positive metrics.
- The paper is difficult to follow, assumes unexplained background, introduces terms before defining them, and mixes motivation, method, experiments, and rebuttal-like discussion.
- Reproducibility is incomplete because the custom split and supplementary repository were unavailable and several baseline configurations, seeds, uncertainty estimates, hardware details, and references were missing.
- Reviewer #1 believes a revision could raise the rating; Reviewers #3 and #4 believe substantial new work beyond a normal revision is required.

## 6. Execution Roadmap

### Phase 0 - Scope and measurement freeze

- Complete M0 and E0.
- Decide whether retrieval and eviction remain contributions.
- Freeze correctness labels, risk budgets, confidence levels, datasets, and primary metrics.

**Exit gate:** One approved method contract and one experiment protocol; no implementation proceeds against ambiguous claims.

### Phase 1 - Safety and reliability

- Implement M1, M2, M3, M4, and M6.
- Build the audited robustness set in E6.
- Add configuration and manifest alignment from M7.

**Exit gate:** The revised method passes unit tests, freshness tests, challenge-set tests, and held-out calibration checks.

### Phase 2 - Scale and matched comparisons

- Implement M5.
- Add cache-level matched baselines in E3.
- Run E8 systems tests.

**Exit gate:** Indexed lookup preserves exhaustive decisions and meets the declared scale-latency target.

### Phase 3 - External validity and end-to-end evidence

- Execute E1, E2, E4, E5, E7, and E9.
- Run the complete experiment matrix only after pilot cells pass.

**Exit gate:** At least two independent natural workloads support the primary claim; Track B preserves answer quality and meets the declared wrong-return budget.

### Phase 4 - Paper decision

- Compare results with the promotion gates.
- If the gates pass, write a narrowly scoped resubmission around safe answer reuse.
- If Track B or external-validity gates fail, publish the cache-decision result as a narrower empirical study and remove deployment claims.

## 7. Priority and Dependency Summary

| Priority | Work | Depends on | Blocks resubmission? |
|---|---|---|---|
| P0 | Serving scope and metrics | None | Yes |
| P0 | Tri-state compatibility and intent representation | Scope | Yes |
| P0 | Freshness and write-back containment | Scope | Yes |
| P0 | Finite-sample risk calibration | Metrics and compatibility | Yes |
| P0 | Indexed candidate lookup | Compatibility contract | Yes |
| P0 | Natural workloads and human audit | Metrics | Yes |
| P0 | Matched cache-level baselines | Indexed/reference lookup | Yes |
| P0 | Track A/B rerun, shift, scale, and reproducibility | Revised method | Yes |
| P1 | Typed retrieval contribution | Core cache results | Only if claimed |
| P1 | Lookup-aligned eviction contribution | Stable write-back | Only if claimed |

## 8. Risk Register

| Risk | Impact | Mitigation |
|---|---|---|
| Natural workloads contain few answer-equivalent repeats | Weak significance | Measure prevalence first and narrow the target domains and claim |
| Freshness verification removes most cache hits | Low utility | Report the safety-coverage frontier; optimize revalidation and TTL by volatility |
| Finite-sample bounds are too conservative | Low EHR | Increase calibration data, pool justified risk groups, or state empirical rather than certified budgets |
| Structured intent extraction remains unreliable | False hits or excessive abstention | Use tri-state outputs, conservative abstention, and restrict supported query classes |
| ANN/indexed lookup changes decisions | Invalid speed comparison | Measure candidate recall against exhaustive lookup and retain an exact reference path |
| End-to-end generation remains poor | Broad claim fails | Separate cache decision from caller-side response quality and remove deployment claims |
| Experiment matrix becomes too large | Delayed completion | Use staged pilot gates and stop weak branches before full LLM runs |
| Data or baselines cannot be redistributed | Reproducibility concern | Publish hashes, builders, small fixtures, configurations, and licensed substitutes |

## 9. Definition of Done

A resubmission is ready only when all of the following hold:

- The method has an explicit supported scope and conservative abstention behavior.
- Every promoted gate and threshold is validated, configured explicitly, and documented consistently.
- Freshness and evidence validity are enforced in the serving path.
- The risk claim includes a finite-sample upper bound or is explicitly framed as empirical.
- Indexed lookup replaces the 100,000-entry linear scan without materially changing decisions.
- Natural multi-domain workloads and a human audit support the main conclusion.
- Matched metadata-filtered and hybrid cache baselines are included.
- Track B preserves downstream answer quality and meets the predeclared wrong-return budget.
- Results include repeated runs or source-level bootstrap intervals, hardware, tail latency, concurrency, and full configurations.
- All data artifacts, code, baseline references, and reproduction instructions are accessible before submission.
