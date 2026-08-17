# GraphSC for AttrSC: A Query-Centric Dynamic Knowledge-Graph Semantic Cache

**Date:** 2026-08-17  
**Research mode:** Standard  
**Decision addressed:** Whether AttrSC should replace rule-based query decomposition and flat query-answer entries with a dynamic, query-centric graph linked to the RAG document store.

## Executive Summary

The idea is technically viable, but its strongest form is not “replace the semantic cache with a knowledge graph.” That description is too broad and is already crowded by prior work. A 2024 paper is explicitly titled *Knowledge Graph-Enhanced Semantic Cache* [17]; CacheRAG stores historical natural-language queries, successful graph-retrieval plans, and verified answers [2]; KGCache caches graph neighborhoods and semantically similar retrieved contexts [3]; and Graph of Records links LLM-generated responses to the source chunks retrieved for them [4]. The defensible AttrSC contribution is narrower: a **query-centric, attribute-parameterized, evidence-versioned graph that safely chooses among answer reuse, document-context reuse, and full RAG**.

The recommended design is a heterogeneous temporal property graph whose immutable `QueryEpisode` nodes hold raw historical queries and embeddings; typed entity, time, numeric, geo, operator, and content signals are stored as indexed properties and, where sharing matters, normalized value nodes. `RETRIEVED` and `SUPPORTED_BY` edges link query and answer artifacts to caller-supplied source-object IDs plus version hashes. The graph is a materialized cache view, while the caller's source system remains authoritative. Source updates invalidate dependent answer artifacts through reverse provenance edges rather than relying on a time-to-live guess.

Lookup should return three states. An `ANSWER_HIT` requires semantic similarity, typed compatibility, query-operation compatibility, current evidence versions, and answer support. A `CONTEXT_HIT` may reuse the historical document neighborhood but must regenerate the answer. A `MISS` executes normal AttrSC RAG and writes a new graph episode. Graph similarity may improve recall, but it must never override a failed hard safety condition. This follows evidence that context reuse can be useful [3][13], while naive answer reuse becomes unsafe under query collisions and document drift [12].

The first implementation should be an ablation-safe sidecar, not a rewrite of `AttrSC`. It should reuse the existing cache-entry embeddings, typed match logic, closed-form threshold, and eviction statistics, and introduce graph-grounded linking only as a new candidate-generation path. Proceed only if it improves correct reuse without increasing unsafe served answers.

**Primary recommendation:** Build a bounded, in-memory `GraphSC` prototype with answer/context/miss routing and document-version invalidation; do not claim broad graph-semantic-cache novelty and do not remove AttrSC v5 until the graph path wins a controlled ablation.

**Confidence:** Medium-high. The architectural primitives are supported by multiple independent systems, but no reviewed experiment yet tests this exact combination on AttrSC's MS MARCO and CRAG Repeat v2 workloads.

## Introduction

### Research Question

Can AttrSC replace pure rule-based textual decomposition with a dynamic knowledge graph in which historical queries are first-class entities, the existing typed attributes become entity parameters, and each query is indexed to the RAG source documents used to answer it?

The question matters because the current design treats cache entries independently. AttrSC decomposes a query into entity, time, numeric, geo, and semantic sub-goals; applies a typed hard gate; then uses a cosine threshold, including the production closed-form threshold `tau(e,q)`, before serving an answer [1]. Each `CacheEntry` can already record opaque caller-supplied provenance identifiers, but those pointers do not create shared structure among historical queries, answers, attributes, and source objects [1]. A graph could expose reuse that a nearest-neighbor entry lookup misses: two differently worded queries may use the same evidence, share part of a reasoning path, or differ only in one typed parameter.

### Scope and Methodology

This investigation covers application-level semantic caching and RAG retrieval reuse. It distinguishes those layers from transformer KV-cache reuse, which optimizes inference mechanics but does not decide whether two queries have the same correct answer. The analysis uses the current AttrSC design and source code as the implementation baseline, then triangulates it against 16 external sources published from 2024 through August 2026. The sources include peer-reviewed papers, primary preprints, and official industry research pages. Evidence spans were persisted separately in `evidence.jsonl`, and major conclusions were checked against at least three neighboring research lines where possible.

The analysis assumes that a caller-owned source system remains the source of truth, that cached answers must remain grounded in identifiable source objects when grounding is required, and that correctness has priority over hit rate. It also assumes the graph is query-centric rather than an attempt to convert an entire source corpus into a perfect ontology. This boundary is important: general GraphRAG construction is expensive and error-prone, while the proposed cache only needs enough structure to reuse prior work safely.

### Key Assumptions

1. Historical queries exhibit repeated entities, intents, evidence neighborhoods, or reasoning patterns. KGCache measured substantial repeated entity access in KGQA workloads, but the magnitude must be re-measured on AttrSC's own streams [3].
2. Document IDs can be paired with stable content or index-version hashes. Without version identity, a graph edge proves past provenance but not current validity.
3. A query graph can fail open to ordinary RAG. A graph outage or low-confidence link should cost latency, not correctness.
4. Numeric and temporal values still require deterministic normalization. Eliminating rule-based *routing* does not eliminate the need to parse exact constraints.

## Main Analysis

### Finding 1: The Broad Idea Is Precedented; the Novelty Must Be the Safety-Preserving Integration

The phrase “knowledge graph semantic cache” is not a defensible novelty claim by itself. Dominic and Pardamean published *Knowledge Graph-Enhanced Semantic Cache for Low-Latency and Cost-Effective Inference in Large Language Models* in 2024 [17]. More importantly, several newer systems independently occupy the design space around the proposal.

CacheRAG is the closest system at the workload-history layer. It stores successful historical query plans, retrieves examples through a domain-to-aspect hierarchy with MMR, and uses those examples to guide later KGQA planning [2]. Its cache entry is formally a natural-language question, query plan, and verified answer; its purpose is continual improvement of graph query planning rather than direct reuse of a document-grounded response [2]. This overlaps with the idea of learning from historical queries but differs in the cached object and serving decision.

KGCache is closest at the graph-cache layer. It caches complete one-hop neighborhoods keyed by entity IDs and separately evaluates semantic reuse of previously retrieved KG contexts [3]. It reports up to 1.91 times acceleration for KG retrieval and up to 1.06 times full-system acceleration for semantic-context caching, with an individual hit up to 3.73 times faster [3]. However, it assumes a static KG snapshot for entity-neighborhood entries, does not organize historical queries as a dynamic evidence graph, and explicitly finds that semantically matched contexts have incomplete entity overlap on CWQ at every tested threshold [3]. This is evidence both for reuse potential and for the danger of treating query similarity as answer equivalence.

Graph of Records is closest at the provenance-topology layer. It turns LLM historical responses and retrieved chunks into graph nodes and connects a response to the chunks used to generate it, then trains graph-enhanced node embeddings for long-context summarization [4]. It demonstrates that generated responses need not be discarded after one RAG call. It is not an online semantic answer cache and does not provide typed compatibility or document-version invalidation.

The broader GraphRAG literature contributes useful retrieval mechanisms but does not, by itself, solve caching. Microsoft GraphRAG builds an entity-and-relation graph plus community summaries for global corpus questions [5]. LightRAG combines graph elements with vector lookup and supports incremental graph updates [6]. HippoRAG uses graph retrieval with Personalized PageRank [7], while KG2RAG starts with semantically retrieved chunks and expands them through graph-linked facts [8]. These systems support graph-aware retrieval; none establishes that an old answer remains safe to serve for a new query.

Temporal graph-memory systems fill another part of the proposal. Zep stores raw episodes, semantic entities, relations, and communities while tracking validity and invalidation times [9]. SodaMem adds explicit provenance spans and `SUPERSEDES`, `CONTRADICTS`, and `UPDATES` edges [10]. Mnemis combines similarity retrieval over a base graph with top-down selection over a hierarchical graph [11]. They show that historical content, temporal validity, and graph structure can coexist, but their objective is agent memory rather than low-latency, correctness-bounded semantic answer caching.

The synthesis is therefore specific. A plausible contribution is: **an attribute-aware semantic cache represented as a query-centric temporal evidence graph, with typed structural compatibility and document-version validation governing answer reuse, and graph-derived document neighborhoods enabling a safer context-only hit**. The graph is not merely a KG behind RAG, a cache of KG neighborhoods, or a graph of conversation memory. Its research question is whether topology and provenance let AttrSC reuse more work at the same unsafe-hit budget.

This positioning also changes the proposed name. `GraphCache`, `KGCache`, `CacheRAG`, and “knowledge graph-enhanced semantic cache” are already occupied or ambiguous [2][3][17]. A working name such as **AttrGraphSC** or **GraphSC-Attr** makes the attribute-aware, query-centric distinction visible without claiming the whole category.

### Finding 2: The Correct Data Model Is a Heterogeneous Temporal Property Graph, Not a Graph of Raw Query Strings Alone

Treating each historical query as a graph entity is a good starting point, but a single node type with all attributes embedded in free text would recreate the current flat cache inside a graph database. The useful design separates immutable observations, reusable canonical concepts, answer artifacts, and authoritative evidence.

The core node is `QueryEpisode`. It is immutable and stores `query_id`, raw text, query embedding, creation time, tenant or security scope, encoder version, and normalized parameters. These parameters include the existing entity, geo, time, numeric, semantic-content, query-operation, predicate, and answer-head signals. Frequently joined values should also have normalized nodes: an entity such as `Christopher Nolan`, a time interval, or a source document can be shared across many query episodes. Scalar values that are used only as filters should remain indexed properties. This hybrid avoids turning every number into a high-degree graph node while preserving graph joins for shared entities and documents.

`Intent` nodes are optional, learned canonicalizations of query families. A query episode may link to an intent through `INSTANCE_OF` or to another episode through `VERIFIED_PARAPHRASE_OF`. These edges must not be created from cosine similarity alone. They should be promoted only after an answer judge, shared evidence, or repeated correct outcomes establish equivalence. Krites provides a useful operational pattern: uncertain near-threshold cases can be verified asynchronously and promoted into a dynamic cache without adding verification latency to the current request [14].

`AnswerArtifact` nodes store the exact answer, answer embedding, model ID, prompt or pipeline version, generation time, confidence, and status. Answers are not properties of query nodes because several queries may safely share one answer, while a single query may have different answers across source versions. Keeping answers as versioned artifacts makes supersession explicit.

`SourceVersion` nodes are lightweight references, not duplicated source objects. Each points to a caller-owned source identifier and carries a content hash, ingestion epoch, or version. The graph records `USED` edges from queries to source objects with optional rank, score, producer version, and timestamp, and `SUPPORTED_BY` edges from answer artifacts to the exact source versions used during generation. KG2RAG demonstrates the value of linking chunks through KG facts after semantic seeding [8], while Graph of Records shows the value of connecting generated responses to retrieved chunks [4]. The proposed schema adds current-version semantics to those links.

Temporal and conflict structure is required because a dynamic graph otherwise accumulates mutually incompatible histories. `SUPERSEDES`, `CONTRADICTS`, and `DERIVED_FROM` edges should be available for answer artifacts, document versions, and normalized facts. Zep's bi-temporal treatment distinguishes when a fact is valid from when the system learned or invalidated it [9]. SodaMem similarly uses explicit validity plus provenance and update relationships [10]. AttrGraphSC does not need a complete temporal knowledge graph on day one, but it does need `valid_from`, `valid_to`, `observed_at`, and `invalidated_at` on evidence-dependent artifacts.

The resulting minimum schema is:

| Object | Key fields | Important edges | Role |
|---|---|---|---|
| `QueryEpisode` | raw query, embedding, typed parameters, operation, timestamp | `RETRIEVED`, `ANSWERED_BY`, `MENTIONS`, `VERIFIED_PARAPHRASE_OF` | Immutable workload observation |
| `Intent` | canonical description, embedding, confidence | `INSTANCE_OF`, `RELATED_TO` | Optional shared semantic abstraction |
| `AttributeValue` | type, canonical value, exact/range representation | `MENTIONS`, `CONSTRAINS` | Shared typed compatibility object |
| `AnswerArtifact` | answer, model/prompt version, confidence, status | `SUPPORTED_BY`, `SUPERSEDES`, `CONTRADICTS` | Reusable but versioned output |
| `DocumentVersion` | `doc_id`, content hash, index epoch | `RETRIEVED`, `SUPPORTED_BY`, `NEXT_VERSION` | Authoritative evidence reference |

This is deliberately a property graph rather than a pure RDF ontology. AttrSC needs fast indexed filtering over exact values and bounded local traversal, not open-ended reasoning over arbitrary predicates. The graph can be implemented as adjacency maps plus vector and property indexes for the prototype; a graph database is an engineering option only after the access pattern is validated.

### Finding 3: Lookup Must Separate Answer Reuse from Evidence-Context Reuse

A graph increases the number of plausible matches. That is valuable for candidate recall, but it makes a binary hit/miss API less appropriate. The safe protocol has three externally visible outcomes:

1. `ANSWER_HIT`: serve a cached `AnswerArtifact` without another generation.
2. `CONTEXT_HIT`: reuse or expand a historical document neighborhood, then generate a fresh answer.
3. `MISS`: perform ordinary typed RAG retrieval and generation, then insert the completed episode.

This split is supported by the systems evidence. Proximity reuses the document sets retrieved for similar queries and reports retrieval-latency reductions of up to 59% while still running generation [13]. KGCache also caches KG context rather than the final response and finds useful speedups, but its incomplete context overlap shows that semantic context matching is not automatically answer-equivalent [3]. GroundedCache argues that output-level answer reuse is the fragile layer and gates it on query similarity, evidence overlap, source-version validity, and answer support [12]. Its reported unsafe-served rate is much lower than a naive semantic cache in its tested workloads, although the paper is a recent preprint and should be treated as directional evidence rather than settled consensus [12].

Candidate generation should begin with approximate nearest-neighbor search over `QueryEpisode` embeddings. From the top `M` episodes, a bounded one- or two-hop expansion collects linked intents, normalized attributes, answers, and document versions. A lightweight personalized PageRank or path-weight score may rerank this subgraph; HippoRAG and Mnemis support the value of combining semantic seeds with graph structure [7][11]. The graph walk must be bounded by node, edge, and wall-clock budgets. CacheRAG's bounded expansion operators are a relevant precedent for controlling graph execution [2].

For candidate episode `e` and query `q`, a prototype ranking function can be written as:

\[
S(e,q)=w_s\,\cos(v_q,v_e)+w_g\,G(e,q)+w_a\,A(e,q)+w_d\,D(e,q)+w_r\,R(e),
\]

where `G` is a bounded graph-proximity score, `A` is typed attribute compatibility, `D` is evidence-neighborhood agreement or availability, and `R` combines recency and observed utility. This score is for ranking only. It is not the serving decision.

An answer may be served only if every required safety predicate holds:

\[
\operatorname{ANSWER\_HIT}(e,q) \iff
H_{attr}\land H_{op}\land H_{scope}\land H_{version}\land
\bigl[\cos(v_q,v_e)\ge\tau(e,q)\bigr]\land
\bigl[\operatorname{support}(a_e,q,D_e)\ge\kappa\bigr].
\]

`H_attr` applies typed entity, geo, time, and numeric compatibility. `H_op` rejects incompatible operations such as “first” versus “latest,” or different predicates over the same entity. `H_scope` enforces tenant and authorization boundaries. `H_version` verifies that every evidence dependency is still current or that the answer's validity interval covers the query. The threshold `tau(e,q)` can initially reuse AttrSC v5's closed-form explicit-conflict and volatility logic [1]. `support` can start as the existing zero-LLM answer/evidence checks and later admit a verified judge. vCache reinforces why the threshold should not collapse back to one global cosine value: it learns a separate threshold per cached embedding to satisfy a user-selected error bound [15].

If the answer gate fails but the linked document neighborhood is current and relevant, the result becomes `CONTEXT_HIT`. The RAG pipeline receives the linked documents as seeds, expands or backfills through the current `AttrRetriever`, and generates a fresh answer. This is a partial-cache hit: it saves retrieval work without taking the risk of returning an obsolete or constraint-mismatched answer. If the graph provides too few valid documents, normal retrieval supplies the remainder. This resembles classical semantic-cache “remainder query” logic, but the remainder here is implemented as RAG backfill rather than a relational predicate.

The distinction produces a strict safety monotonicity rule: graph features may promote `MISS` to `CONTEXT_HIT`, and verified evidence may promote `CONTEXT_HIT` to `ANSWER_HIT`; graph similarity alone may never promote a candidate past a failed typed, scope, version, or support gate. This rule preserves the conceptual role of AttrSC Tier 1 while allowing graph-based candidate discovery to replace pure rule-based decomposition as the primary router.

### Finding 4: “No Rule-Based Decomposition” Still Requires Graph Grounding and Deterministic Value Normalization

The proposal correctly targets a weakness in the current pipeline: rule-based spaCy NER and regular expressions treat each query independently, are sensitive to casing, and cannot exploit the attributes and evidence observed in earlier interactions [1]. The replacement, however, should not be an unconstrained LLM that emits a new schema on every request. CacheRAG reports non-deterministic attribute extraction and schema hallucination as core failure modes, and addresses them by separating a schema-agnostic intermediate representation from a schema-aware backend adapter [2].

The recommended replacement is a `GraphGrounder`, not “no decomposition.” It performs four operations on the critical path. First, it embeds the raw query and retrieves candidate query episodes, entity nodes, attribute values, and caller-visible source references through dense and lexical indexes. Second, it grounds surface mentions against existing graph objects and an optional caller-supplied attribute resolver; the type comes from the matched object's schema rather than from a fresh NER label. Third, it normalizes exact numeric and temporal expressions using deterministic parsers. Fourth, it returns a compact `GroundedQuery` containing linked node IDs, unlinked spans, exact constraints, operation, and confidence.

This approach changes the source of structure. In current AttrSC, text rules create sub-goals first and those sub-goals select cache entries and documents [1]. In GraphSC, historical query and document nodes propose candidate meanings; exact parsers then validate hard constraints. The semantic catch-all remains the raw query embedding. A failure to ground an entity does not invent a value—it simply lowers graph confidence and routes the request toward context reuse or ordinary RAG.

Asynchronous enrichment can handle the expensive work. On a miss, the already-required RAG and generation path produces retrieved documents, an answer, and observable provenance. A background extractor may propose new entities, relations, canonical intents, or paraphrase edges. These proposals should enter a pending state and become active only after deterministic checks, repeated agreement, or a verifier accepts them. Krites demonstrates the value of verifying ambiguous near-threshold cases off the serving path and promoting approved results later [14].

Two representation errors require explicit controls. The first is entity-resolution collapse: similar names or topics merge into a high-degree hub and unrelated queries inherit each other's evidence. GraphRAG's initial implementation used exact string matching for entity reconciliation and noted that softer approaches were possible [5]; Zep instead combines embedding and full-text candidates with an LLM resolver [9]. For a cache, false merges are more dangerous than duplicate nodes, so the initial policy should favor duplicates and link them later through `POSSIBLY_SAME_AS` before promotion to `SAME_AS`.

The second error is graph-induced confirmation bias. Once a wrong intent or query-document edge exists, graph traversal may repeatedly surface it, and future answers may strengthen the same bad neighborhood. The store therefore needs immutable raw episodes, provenance on every derived edge, confidence decay, negative feedback, and an edge status of pending, active, or rejected. The raw episode is the audit record; the derived graph is a revocable interpretation. Zep's separation of episodic raw data from semantic entity structure and SodaMem's requirement for provenance on durable facts support this separation [9][10].

In short, the graph can replace rule-based decomposition as the **primary semantic router**, but exact time, numeric, authorization, and version checks remain deterministic. Removing those checks would discard the most valuable part of AttrSC: the ability to reject structurally incompatible high-cosine matches before answer reuse.

### Finding 5: Dynamic Maintenance, Invalidation, and Eviction Are More Important Than the Choice of Graph Database

A dynamic cache graph accumulates value only if updates preserve correctness and bounded cost. The graph database choice is secondary to four invariants: provenance completeness, version-aware invalidation, bounded degree and traversal, and utility-aware capacity control.

Every online insertion should be a small transaction. After a RAG miss completes, the system writes one immutable query episode, one answer artifact, `RETRIEVED` edges to ranked document versions, `SUPPORTED_BY` edges from the answer, and normalized attribute links. If a crash occurs before the transaction commits, the request remains an ordinary uncached RAG result. If the graph write succeeds but later enrichment fails, the raw episode and evidence are still usable.

Source updates should drive invalidation through reverse dependencies. When the caller reports that source version `d@v1` was replaced by `d@v2`, the graph marks `d@v1` non-current and finds answer artifacts reached by incoming `SUPPORTED_BY` edges. Those artifacts become stale or require revalidation. New answers should not overwrite old artifacts; they should create a new version linked by `SUPERSEDES`. This is stronger than a generic TTL because it invalidates exactly the answers that depend on changed evidence. Zep and SodaMem show how validity intervals and explicit supersession preserve both current state and history [9][10].

The graph must also control hub growth. A popular document, entity, or generic intent can connect to thousands of query episodes, making expansion expensive and semantically noisy. Expansion should cap per-relation fan-out, prefer high-confidence and recent edges, and sample diverse neighbors rather than traversing all edges. CacheRAG's MMR selection is relevant because structurally redundant historical examples consume budget without adding information [2]. LightRAG shows that incremental union-based updates can avoid full graph reconstruction, but it does not remove the need for deduplication and periodic maintenance [6].

Eviction should operate on a closure rather than isolated nodes. Deleting one query episode may leave an answer or intent still referenced by other episodes; deleting a document reference may invalidate several answers. Define the eviction unit as the candidate episode plus any exclusively owned answer and derived edges. Shared entities, document-version nodes, and intents remain until their reference counts reach zero or a separate retention rule selects them.

AttrSC's current lookup-aligned eviction provides a useful starting point because it combines observed utility, recency, rarity, and priority [1]. For a graph record, extend utility with marginal topology:

\[
U_G(x)=U_{serve}(x)+\lambda_c\,C_{unique}(x)+\lambda_p\,P_{provenance}(x)-\lambda_s\,B_{storage}(x)-\lambda_h\,H_{hub}(x),
\]

where `C_unique` is the unique query or evidence coverage lost on eviction, `P_provenance` rewards artifacts needed to explain active answers, `B_storage` is byte cost, and `H_hub` penalizes low-information high-degree structures. This is a synthesis rather than a formula established by the cited papers. It preserves AttrSC's emphasis on lookup utility while acknowledging that graph items have shared and asymmetric value.

Semantic-cache eviction research also warns that frequency alone is insufficient because serving a near match can incur a mismatch cost [16]. In GraphSC, an entry that produces many candidate exposures but few safe answer or context hits should lose value even if it is frequently traversed. Track separate counters for candidate exposure, context reuse, correct answer reuse, rejected collisions, stale invalidations, and bytes saved. These are more informative than a single hit count.

The prototype should use an embedded implementation: Python dataclasses, adjacency dictionaries, NumPy arrays, and a cache-entry vector index. This makes the experiment measure the algorithm rather than networked graph-database overhead. If the design wins, a production store can be selected using observed access patterns—likely vector top-k followed by bounded property and adjacency reads—rather than assumed requirements.

### Finding 6: AttrSC Can Test the Idea Incrementally Without Destabilizing the Production v5 Path

The repository already contains the cache-side prerequisites. `CacheEntry` stores a query embedding, typed buckets, optional opaque provenance IDs, recency, confidence, hit count, content tokens, query operation, predicate, and answer head [1]. The production cache has a closed-form per-entry threshold and a lookup-aligned eviction path [1]. GraphSC should compose these pieces and accept any source-version signals through a narrow caller interface.

An ablation-safe implementation can introduce six modules:

| Proposed module | Responsibility | Reused AttrSC capability |
|---|---|---|
| `attrhc.cache.graph_schema` | Query, answer, attribute, and document-version records | `CacheEntry`, `AttrPayload` concepts |
| `attrhc.cache.graph_store` | Transactional insert, adjacency, property indexes, reverse provenance | Existing in-memory/pickle patterns |
| `attrhc.cache.graph_grounder` | Dense/lexical linking and exact-value normalization | Encoder, `AttributeIndex`, numeric/time parsers |
| `attrhc.cache.graph_lookup` | ANN seed, bounded expansion, rank, three-state routing | `compute_tau_v5`, hard-gate match helpers |
| `attrhc.cache.graph_maintenance` | Version invalidation, edge promotion, compaction | Feedback and confidence updates |
| `attrhc.cache.graph_eviction` | Closure-aware utility and capacity control | Lookup-aligned eviction statistics |

The top-level experimental API should remain narrow:

```python
result = graph_cache.lookup(
    query=query,
    query_emb=query_emb,
    source_resolver=source_resolver,
    source_epoch=source_epoch,
)

# result.state in {ANSWER_HIT, CONTEXT_HIT, MISS}
# result.answer is populated only for ANSWER_HIT
# result.seed_doc_ids is populated for CONTEXT_HIT
```

On `ANSWER_HIT`, the existing RAG pipeline may return the cached answer. On `CONTEXT_HIT`, it calls `AttrRetriever.retrieve_with_seed` or a sub-goal-aware equivalent and regenerates. On `MISS`, current production behavior is unchanged. The existing `AttrSC.lookup_two_tier` and `lookup_tier2_v5` remain untouched as baselines.

The experimental runner should also be separate, for example `experiments/exp_graph_semantic_cache.py`, and should import the same dataset loaders, encoder, LLM accounting, and per-query schema used by `exp_msmarco_balanced.py`. This enables paired comparisons per query rather than comparing independent aggregate runs.

The current MS MARCO and CRAG Repeat v2 artifacts should remain the main and supplemental data sources, consistent with repository policy. However, their existing paraphrase, hard-negative, and novel strata are not sufficient to demonstrate graph-specific value. Add a derived `GraphCacheBench` stream with six controlled regimes: paraphrase with shared evidence; same entity but different predicate; same intent but different entity; temporal or numeric mutation; shared-document multi-step queries; and document-version updates that make a prior answer stale. Workload order should include shuffled, temporally local, and Zipf-skewed streams because cache performance depends on arrival order.

The primary correctness metric should be unsafe-served rate—the fraction of all requests that receive a wrong cached answer—alongside conditional false-hit rate [12]. Existing EM, F1, hit state, latency, LLM-call, and token accounting should remain. Add context-hit rate, answer-hit rate, retrieval Recall@k, evidence-version rejection count, p50/p95 graph overhead, insertion time, bytes per episode, and invalidation fan-out.

The decisive ablations are:

1. AttrSC v5 flat cache.
2. Vector-only query episodes with no graph expansion.
3. Query-to-document edges only.
4. Query-to-document plus typed attribute properties.
5. Full graph scoring without answer reuse, allowing only context hits.
6. Full graph with version and answer-support gates.
7. Full graph without each individual safety gate.
8. Rule-based decomposition versus graph grounding versus their hybrid.

The experiment should pre-register two go/no-go conditions. First, GraphSC must not increase unsafe-served rate relative to AttrSC v5 beyond the confidence interval of the paired run, and it should produce zero unsafe answer hits in the explicit document-drift regime. Second, either correct answer reuse or context reuse must yield a material reduction in LLM/retrieval cost after graph overhead. If only context reuse wins, the result is still valuable, but it should be positioned as a graph-assisted retrieval cache rather than an answer cache.

## Synthesis & Insights

The literature divides the problem into three layers that are often conflated. GraphRAG systems improve **what evidence is retrieved** [5][6][7][8]. Semantic caches decide **what past computation can be reused** [13][15][16]. Temporal graph memories determine **what historical information is current and how it is related** [9][10][11]. The proposed AttrGraphSC is interesting only where these layers intersect.

The central new insight is that the graph should represent **proof of reusable work**, not merely semantic relatedness. A path such as `new query -> verified paraphrase -> prior query -> answer -> current document versions` is a compact reuse certificate. A different path such as `new query -> shared entity -> prior query -> stale document version` is useful for retrieval hints but not sufficient for answer reuse. Topology therefore informs the *kind* of hit, while typed and version predicates determine whether the hit is safe.

A second insight is that historical queries should remain episodic nodes even after canonical intents are learned. Collapsing paraphrases into one mutable intent node loses counterexamples, timestamps, model versions, and the ability to undo a wrong merge. Zep's episode/semantic separation and SodaMem's evidence-grounded facts point toward the same principle [9][10]. Canonical nodes are indexes over history, not replacements for history.

A third insight is that graph-based retrieval can reduce dependence on query-side rule extraction without eliminating structure. The graph moves structure acquisition toward write time, when RAG evidence and an answer are available. Query time then becomes a cheaper grounding problem against an accumulated schema. This amortizes extraction across repeated queries, but only if asynchronously proposed edges are revocable and exact constraints remain deterministic.

Finally, the answer/context distinction turns a possible failure into a useful intermediate result. If graph topology retrieves the right documents but cannot prove answer equivalence, the system still saves work and regenerates. This makes the research less brittle than an all-or-nothing answer cache and creates a clean progression from retrieval optimization to verified answer reuse.

## Limitations & Caveats

### Counterevidence Register

The graph may not earn its maintenance cost. KGCache reports large acceleration for individual graph-cache hits but only up to 1.06 times full-system acceleration in the evaluated semantic-context configurations because hit rate and KG time are small parts of the whole request [3]. Proximity obtains substantial retrieval savings using an approximate query-to-document key-value cache without graph traversal [13]. If GraphSC cannot beat that vector-only ablation, topology is unnecessary complexity.

Graph retrieval can also reduce precision. KGCache observed incomplete entity overlap for semantically reused CWQ contexts at every evaluated threshold [3]. Microsoft GraphRAG targets global sensemaking rather than point-answer cache equivalence, and its authors identify limited evaluation breadth and remaining fabrication analysis as open issues [5]. These findings support a bounded context-reuse path but challenge any assumption that richer graph context automatically makes an old answer safer.

### Known Gaps and Uncertainties

The strongest direct neighbors are very recent. CacheRAG, KGCache, SodaMem, and GroundedCache are 2026 preprints [2][3][10][12]. Their reported results establish feasibility in their own settings but do not prove generalization to AttrSC, and several use different datasets, LLMs, judges, or cost accounting. GraphRAG, HippoRAG, Graph of Records, KG2RAG, and Mnemis have stronger publication status, but they optimize retrieval or memory rather than semantic answer-cache safety [4][5][7][8][11].

No source found in this review evaluates the exact proposed system: historical queries as graph episodes, AttrSC-style typed parameters, answer and document-context reuse as separate states, and reverse invalidation from versioned RAG evidence. The novelty conclusion is therefore a best-effort literature position, not a patentability or exhaustive prior-art opinion. The existence of a paper already named *Knowledge Graph-Enhanced Semantic Cache* materially weakens any broad naming or category claim [17].

The current AttrSC datasets are optimized for paraphrase, hard-negative, and novel-query behavior, not graph topology. A graph may show little advantage if query histories do not share documents, entities, or multi-step relations. Conversely, a synthetic stream can exaggerate locality. Results need both the existing natural workload and controlled graph-specific regimes.

Graph construction cost is not free. Entity resolution, intent induction, and background verification consume tokens and can create delayed consistency. The proposed sidecar and asynchronous enrichment reduce critical-path risk, but the total-cost comparison must include ingestion, maintenance, invalidation, and storage—not only lookup latency.

Security and privacy boundaries become more complex because graph edges make cross-query relationships explicit. Multi-tenant systems must partition or authorize every traversal, and derived intent or entity nodes must not connect users unless policy permits it. A malicious or erroneous query can also poison graph topology; GroundedCache's adversarial cache regimes show why semantic similarity alone is insufficient [12]. These issues are design requirements for production, although the proposed single-workload prototype can test them only partially.

## Recommendations

### Immediate Actions

1. **Write a one-page design contract before implementation.** Fix the node and edge schema, three lookup states, safety predicates, content-version identity, graph budgets, and fail-open behavior. Treat the caller-owned source system as authoritative and the graph as a rebuildable materialized view.

2. **Instrument the current pipeline first.** Add document content hashes or index epochs and measure, for every existing query, overlap among nearest cache entries, retrieved document sets, typed attributes, and answers. This establishes whether the workload contains graph-reusable structure before building the graph.

3. **Prototype context reuse before answer reuse.** Implement query-to-document edges and `CONTEXT_HIT` seeding. This tests the graph's core recall and latency value without changing answer correctness.

4. **Add answer reuse only behind all gates.** Reuse the current typed compatibility and `tau(e,q)` logic, then add evidence-version and support checks. Log which gate blocks each candidate.

### Phased Implementation

**Phase 0 — Workload audit (approximately one week).** Build an offline bipartite query-document graph from existing per-query results. Report degree distributions, repeated document neighborhoods, connected components, paraphrase versus hard-negative separability, and potential context-hit coverage.

**Phase 1 — Minimal graph sidecar (one to two weeks).** Add `QueryEpisode`, `AnswerArtifact`, and `DocumentVersion` records; query-document and answer-document edges; vector seed lookup; bounded one-hop expansion; and `CONTEXT_HIT`. Use in-memory storage and no new service dependency.

**Phase 2 — Safe answer routing (one to two weeks).** Add typed properties, operation compatibility, version invalidation, answer support, and `ANSWER_HIT`. Run paired ablations against AttrSC v5.

**Phase 3 — Graph grounding and enrichment.** Replace rule-based semantic routing with graph grounding while keeping deterministic numeric/time checks. Add asynchronous intent and entity-edge promotion only if Phase 2 shows value.

### Decision Rule

Proceed toward a production integration only if the full graph path improves correct answer-plus-context reuse after accounting for graph overhead and does not worsen unsafe-served rate. If the graph helps retrieval but answer reuse remains too conservative or unsafe, retain it as a document-context cache. If vector-only query-to-document reuse performs as well as graph expansion, stop at the simpler design.

## Bibliography

[1] AttrSC Project (2026). “AttrSC Design v5.” Technical documentation. https://github.com/doctorjia/AttrHC/blob/main/docs/AttrSC_design_v5.md (Retrieved: 2026-08-17).

[2] Sun, Y., and Chen, L. (2026). “CacheRAG: A Semantic Caching System for Retrieval-Augmented Generation in Knowledge Graph Question Answering.” arXiv:2604.26176. https://arxiv.org/abs/2604.26176 (Retrieved: 2026-08-17).

[3] Stanic, U., Yuan, C., Laskar, S., and Azad, A. (2026). “KGCache: Amortized Subgraph Retrieval for KG Reasoning with LLMs.” arXiv:2608.07954. https://arxiv.org/abs/2608.07954 (Retrieved: 2026-08-17).

[4] Zhang, H., Feng, T., and You, J. (2025). “Graph of Records: Boosting Retrieval Augmented Generation for Long-context Summarization with Graphs.” Proceedings of ACL 2025. https://aclanthology.org/2025.acl-long.1159/ (Retrieved: 2026-08-17).

[5] Edge, D., et al. (2024). “From Local to Global: A Graph RAG Approach to Query-Focused Summarization.” arXiv:2404.16130. https://arxiv.org/abs/2404.16130 (Retrieved: 2026-08-17).

[6] Guo, Z., et al. (2024). “LightRAG: Simple and Fast Retrieval-Augmented Generation.” arXiv:2410.05779. https://arxiv.org/abs/2410.05779 (Retrieved: 2026-08-17).

[7] Gutierrez, B. J., et al. (2024). “HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models.” Advances in Neural Information Processing Systems. https://arxiv.org/abs/2405.14831 (Retrieved: 2026-08-17).

[8] Zhu, X., Xie, Y., Liu, Y., Li, Y., and Hu, W. (2025). “Knowledge Graph-Guided Retrieval Augmented Generation.” Proceedings of NAACL 2025. https://aclanthology.org/2025.naacl-long.449/ (Retrieved: 2026-08-17).

[9] Rasmussen, P., Paliychuk, P., Beauvais, T., Ryan, J., and Chalef, D. (2025). “Zep: A Temporal Knowledge Graph Architecture for Agent Memory.” arXiv:2501.13956. https://arxiv.org/abs/2501.13956 (Retrieved: 2026-08-17).

[10] Wan, F., Wu, C., and Lyu, N. (2026). “SodaMem: Evidence-Grounded Temporal Graph Memory for LLM Agents.” arXiv:2608.08055. https://arxiv.org/abs/2608.08055 (Retrieved: 2026-08-17).

[11] Tang, Z., et al. (2026). “Mnemis: Dual-Route Retrieval on Hierarchical Graphs for Long-Term LLM Memory.” Proceedings of ACL 2026. https://aclanthology.org/2026.acl-long.1096/ (Retrieved: 2026-08-17).

[12] Shah, S. H. (2026). “Grounded Cache Routing for Retrieval-Augmented Generation: When Is It Safe to Reuse an Answer?” arXiv:2605.27494. https://arxiv.org/abs/2605.27494 (Retrieved: 2026-08-17).

[13] Bergman, S., et al. (2025). “Leveraging Approximate Caching for Faster Retrieval-Augmented Generation.” Proceedings of Middleware 2025. https://arxiv.org/abs/2503.05530 (Retrieved: 2026-08-17).

[14] Singh, A. K., Wang, H., Attaluri, L. N. S., Chiam, T., and Zhu, W. (2026). “Asynchronous Verified Semantic Caching for Tiered LLM Architectures.” Apple Machine Learning Research. https://machinelearning.apple.com/research/semantic-caching (Retrieved: 2026-08-17).

[15] Schroeder, L. G., et al. (2026). “vCache: Verified Semantic Prompt Caching.” ICLR 2026. https://openreview.net/forum?id=zF0A0xw3HZ (Retrieved: 2026-08-17).

[16] Liu, X., et al. (2026). “Semantic Caching for Low-Cost LLM Serving: From Offline Learning to Online Adaptation.” IEEE INFOCOM 2026. https://www.microsoft.com/en-us/research/publication/semantic-caching-for-low-cost-llm-serving-from-offline-learning-to-online-adaptation/ (Retrieved: 2026-08-17).

[17] Dominic, N., and Pardamean, B. (2024). “Knowledge Graph-Enhanced Semantic Cache for Low-Latency and Cost-Effective Inference in Large Language Models.” ICIMTech 2024, pp. 340–344. https://ieeexplore.ieee.org/document/10780864 (Retrieved: 2026-08-17).

## Appendix: Methodology

### Research Process

The investigation followed a standard deep-research workflow. Scope was first grounded in the current AttrSC design, cache entry schema, hard-gate lookup, and threshold implementation. Research then covered five independent lines: semantic answer caching, reusable intermediate caching, KGQA plan and neighborhood caching, graph-based RAG, and temporal graph memory. The closest systems were inspected in full-text PDF form where available. Evidence was persisted with stable source IDs before synthesis.

Triangulation compared systems at the level of cached object, graph role, update model, serving decision, provenance, and correctness gate. The outline was refined after CacheRAG and KGCache revealed a stronger novelty collision than the initial framing implied. The resulting recommendation therefore emphasizes answer/context routing and versioned evidence rather than the generic use of a graph.

### Sources and Credibility

Seventeen sources were registered: one primary project specification, eleven academic conference papers or preprints, one official industry research paper, one official corporate research publication, and three additional primary academic records. Temporal coverage is 2024 through 2026. The mechanical source evaluator produced a mean score of 74.0/100, with six high-trust, nine moderate-trust, and two low-trust classifications. The two ACL Anthology records were mechanically under-scored because that domain is absent from the evaluator's authority allow-list; their peer-reviewed venue status was considered during human review. Recent unreviewed preprints were not treated as sole support for the core architecture.

### Claims-Evidence Table

| Claim | Evidence | Sources | Confidence |
|---|---|---|---|
| Broad graph-semantic-cache novelty is unavailable | Direct prior title plus overlapping plan, context, and response graphs | [2], [3], [4], [17] | High |
| Query-document graph structure can improve reusable retrieval context | Retrieval-result caching and graph-guided expansion | [3], [8], [13] | Medium-high |
| Answer reuse needs stronger gates than semantic similarity | Verified thresholds, asynchronous verification, evidence/version routing | [12], [14], [15] | High |
| Temporal validity and provenance belong in the graph schema | Episode/fact validity and explicit supersession | [9], [10] | High |
| A hybrid semantic-plus-graph retriever is preferable to graph-only traversal | GraphRAG, LightRAG, HippoRAG, KG2RAG, and Mnemis mechanisms | [5], [6], [7], [8], [11] | Medium-high |
| The exact AttrSC integration remains unvalidated | No source evaluated the complete combination on AttrSC workloads | [1]–[17] | High |

### Quality Control

The report was checked for complete bibliography coverage, claim-level citations, unsupported novelty language, and separation of sourced results from proposed design synthesis. Quantitative results are attributed to the originating paper and are not compared as if they came from one common benchmark. The Markdown, HTML, PDF, evidence ledger, source registry, claim ledger, and run manifest are stored together for reproducibility.

## Report Metadata

**Research mode:** Standard  
**Total sources:** 17  
**Generated:** 2026-08-17  
**Validation status:** Passed structural, bibliography, HTML, and citation checks on 2026-08-17. The live citation check verified 15 of 17 URLs; the private project-document URL returned HTTP 404 without repository access, and IEEE Xplore returned an asynchronous HTTP 202 response. No citation was flagged as suspicious.
