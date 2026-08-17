# VLDB Reject Review Summary

**Paper:** AttrSC: An Attribute-Aware Semantic Cache for Efficient Retrieval-Augmented Generation  
**Paper ID:** 793  
**Track:** PVLDB Research, July 2026  
**Decision:** Reject  
**Source:** `Conference Management Toolkit - View review.pdf`

## Decision Summary

The reviewers agree that AttrSC addresses a relevant failure mode in RAG semantic caching: high embedding similarity does not ensure answer equivalence when entities, dates, quantities, locations, or requested operations differ. They also recognize the clarity and auditability of the two-tier design.

However, the paper is not ready for acceptance. The principal concerns are limited novelty relative to metadata-filtered or hybrid retrieval, reliance on handcrafted heuristics, evaluation on a single synthetic workload tailored to the method, weak end-to-end and streaming results, incomplete reproducibility, and unsupported error-budget guarantees. Reviewers #3 and #4 believe the necessary work exceeds a revision; Reviewer #1 considers the concerns potentially addressable.

## Reviewer #1 - Reject

- Recognizes AttrSC as addressing an important semantic-cache failure mode through typed compatibility checks and calibrated cosine thresholds.
- Finds the experimental results promising relative to existing semantic-cache baselines and praises the clear system overview.
- Requests evidence that answer-equivalent repeated queries are sufficiently common in real RAG workloads to justify complete-answer caching.
- Questions whether the attribute taxonomy generalizes to complex queries involving predicates, relations, negation, or multi-hop reasoning.
- Notes heavy dependence on rule-based decomposition, manually defined comparators, and handcrafted risk features; asks how much redesign is needed for new domains.
- Requests justification and ablation of the type-specific one-sided or "side-empty" compatibility policies.
- Raises the risk of repeatedly serving stale or incorrect cached answers because answer validity and freshness are not checked.
- Finds the metric definitions and reporting inconsistent, particularly for EHR, raw hit rate, LLM calls, EM, and `FP_REM`.
- Questions whether LLM-generated paraphrases and constructed hard negatives represent real user traffic.
- Requests comprehensive evaluation on additional datasets and domains beyond CRAG Repeat v2.
- Requests testing under domain and temporal distribution shifts to determine whether threshold recalibration is required.
- States that addressing these concerns could raise the rating; confidence: expert.

## Reviewer #3 - Reject

- Credits the paper with identifying a practical limitation of cosine-based semantic caching.
- Views the two-tier compatibility-and-similarity architecture as logically structured and appreciates avoiding expensive LLM-judge calls.
- Finds the paper poorly structured and difficult to follow, with inadequate introductory context, undefined terminology, and methods and results presented prematurely.
- Says the need for semantic caching is insufficiently justified given optimized vector-database retrieval.
- Finds the distinction from GPTCache, vCache, traditional caching, and related approaches inadequately explained.
- Views the supported query types and compatibility rules as narrow and hardcoded.
- Requests a clear explanation of corpus attribute enrichment, application-defined schemas, deployer inputs, and associated manual effort.
- Considers parts of the formalism unhelpful, particularly results that assume perfect extraction and comparison.
- Regards the custom hard-negative benchmark as artificially aligned with AttrSC's rules and notes that the relevant split is not public.
- Finds the superiority claimed from Table 5 unclear.
- Requests a complete overhead evaluation covering all system components.
- Highlights severe degradation in realistic streaming scenarios.
- Notes that the supplementary GitHub repository is unavailable.
- Identifies citation problems: Reference 37 should cite the NeurIPS publication, and references for GenCache, Cortex, and Krites are missing.
- Does not believe a revision would be sufficient; confidence: knowledgeable in the sub-area.

## Reviewer #4 - Reject

- Recognizes the importance of preventing incorrect reuse of complete RAG answers.
- Praises the typed-gate/dense-similarity separation as clear and auditable.
- Appreciates that the evaluation reports false hits, answer quality, model calls, latency, ablations, and negative deployment results.
- Finds the novelty incremental because the lookup resembles metadata-filtered or hybrid retrieval applied to cache candidates.
- Requests a precise technical distinction and matched comparisons against filtered or hybrid retrieval controls.
- Notes that the strongest result relies on oracle benchmark answers and disables test-time write-back, limiting its relevance to deployed systems.
- Highlights weak end-to-end results: generated-answer Track B has F1 0.2459; dynamic queries have F1 0.0780 and wrong-return probability 0.5581.
- Notes poor scaling: the linear scan reaches 1,227.4 ms median lookup latency at 100,000 cache entries.
- Finds the typed retriever and eviction policy insufficiently isolated and evaluated.
- Rejects the claimed strict error-budget guarantee because it substitutes empirical estimates for the true residual-error probability without a finite-sample or high-probability bound.
- Finds the adaptive estimator, risk-bin statistics, budget configuration, and several baselines under-specified.
- Questions the external validity of LLM-generated paraphrases and single-attribute-swap hard negatives tailored to the compatibility gate.
- Identifies missing human-label audits, natural query streams, repeated runs, uncertainty estimates, hardware details, concurrency measurements, tail latency, and complete baseline configurations.
- Does not believe a revision would be sufficient; confidence: knowledgeable in the sub-area.

## Priority Areas for a Resubmission

- Establish the practical prevalence and value of answer-level reuse using real RAG workloads.
- Clarify the technical novelty relative to metadata-filtered and hybrid retrieval, supported by matched baselines.
- Broaden the query model beyond simple attribute substitutions and explain how the system adapts to new domains.
- Replace or rigorously validate heuristic components, including side-empty policies and adaptive thresholding.
- Reframe the false-positive budget as an empirical calibration target unless a valid finite-sample guarantee is added.
- Evaluate on multiple realistic datasets, natural query streams, domain shifts, and temporal drift.
- Strengthen end-to-end evaluation with generated answers, test-time write-back, freshness checks, and error-propagation analysis.
- Isolate retrieval and eviction contributions and report complete system overhead, scale, concurrency, and tail latency.
- Release the benchmark splits, code, configurations, hardware details, repeated-run results, uncertainty estimates, and human-label audits.
- Rewrite the paper for clearer motivation, organization, terminology, contribution boundaries, and related-work positioning.
