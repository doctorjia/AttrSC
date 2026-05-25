# Paper Framework: Constraint-Aware Retrieval for Analytical Long-Context QA

---

## 1. Background

Large Language Models (LLMs) are increasingly deployed for complex question answering over large private corpora — financial reports, legal case archives, scientific literature. These scenarios are characterized by two features: (1) the relevant evidence is **scattered across multiple documents** that together exceed the LLM's context window, and (2) the queries are **analytical** in nature — they ask not merely *where* certain information appears, but require *comparing*, *ranking*, or *filtering* values across many documents.

Retrieval-Augmented Generation (RAG) was introduced to address the first challenge: instead of feeding an entire corpus to the model, a retrieval module selects a small subset of relevant chunks, reducing token cost. However, existing RAG methods were designed around the assumption that relevant evidence is *sparse* — most chunks are irrelevant to the query, and retrieval must identify the rare few that contain the answer. This assumption breaks down for **analytical queries**, where the required evidence is not sparse but *uniformly distributed*: every document in the corpus contains exactly the attribute being queried (e.g., every financial report contains "total revenue"). For these queries, the problem is not to find relevant documents, but to select only those documents whose attribute *values* satisfy the query's constraint — a task that no current retrieval method addresses.

---

## 2. Related Works

### 2.1 Standard RAG
Dense retrieval (Karpukhin et al., 2020; Reimers & Gurevych, 2019) ranks chunks by semantic similarity to the query. For analytical queries over a homogeneous corpus (e.g., financial reports from N companies), all chunks have nearly identical semantic distance to the query, providing no basis for selection. Top-K retrieval either includes too many chunks (high cost) or arbitrarily excludes relevant ones (low recall).

### 2.2 Long-Context LLMs
Extending the context window (Xiong et al., 2024; Liu et al., 2024) sidesteps retrieval entirely by feeding the full corpus. This achieves complete coverage but at token costs proportional to corpus size — infeasible at scale and wasteful when only a small fraction of documents satisfy the query constraint.

### 2.3 Query Decomposition for RAG
Methods such as RQ-RAG (Chan et al., 2024) and similar query rewriting approaches decompose complex queries into sub-queries to improve retrieval precision. These methods improve *semantic* targeting but do not model the *relational structure* of analytical constraints (max, rank, threshold). The decomposed sub-queries still rely on semantic similarity for retrieval.

### 2.4 RAG with Structured Data
Systems that convert documents into knowledge graphs (GraphRAG, Microsoft 2024) or tables (StructRAG, 2024) before retrieval enable structured lookups. However, these approaches require complete offline transformation of all documents into a fixed schema — an expensive, schema-dependent preprocessing step that generalizes poorly to heterogeneous corpora. Moreover, KG-based retrieval is designed for entity-relationship traversal, not for numerical value comparison across entities.

### 2.5 Multi-hop and Iterative RAG
IRCoT (Trivedi et al., 2022), FLARE (Jiang et al., 2023), and related iterative retrieval methods improve coverage for multi-step reasoning by interleaving retrieval with generation. These address the *sequential dependency* between retrieval steps but do not address the *value comparison* problem: multiple retrieval rounds over the same homogeneous corpus still retrieve the same undifferentiated chunks.

### 2.6 Cost-Efficient RAG
Recent work has focused on reducing token costs via chunk merging (RECOMP, Xu et al., 2023), prefix caching (vLLM), and adaptive retrieval depth. These methods operate on the *granularity* of retrieved content but not on the *constraint satisfaction* criterion for selecting which chunks to retrieve in the first place.

---

## 3. Motivations

### 3.1 Analytical Queries Are Pervasive and Structurally Distinct

In real-world long-context QA applications — financial analysis, legal case review, academic literature survey — a large fraction of queries are **analytical**: they ask the system to compare, rank, or filter entities based on attribute values. An analysis of the Loong benchmark (a widely-used long-context QA benchmark spanning financial reports, legal documents, and academic papers) shows that among Comparison-level queries:

- **72%** are MAX/MIN queries (e.g., "Which company has the highest total revenue?")
- **14%** are RANK/SORT queries (e.g., "List companies by operating cash flow in ascending order")
- **6%** are THRESHOLD queries (e.g., "How many companies have inventory exceeding ¥1B?")

These query types share a common structure: they specify an **attribute** (e.g., "total revenue"), a **comparison operator** (max, rank, ≥), and a set of **candidate entities** (N companies). Answering them requires knowing the attribute *value* in each entity's document — not merely whether the attribute is mentioned.

### 3.2 The Retrieval Coverage Collapse Problem

For analytical queries, existing retrieval methods face a fundamental failure mode we term **retrieval coverage collapse**:

- **Semantic similarity** retrieval (dense/BM25): all N company financial reports are equally relevant to "Which company has the highest revenue?" — they all discuss revenue, use the same terminology, and have similar semantic distance to the query. Semantic ranking provides no discrimination.
- **Keyword presence** retrieval: the attribute keyword ("total revenue") appears in every company's financial report. Presence signal φ = 1 for all N chunks simultaneously.
- **Consequence**: the retrieval module, lacking information about actual values, is forced to return all N chunks. For N=6 (the most common case in Loong), this equals the full-context LLM cost — all retrieval-induced savings are lost.

This is not a marginal edge case. For MAX/MIN queries, which are 72% of comparison queries, **retrieval is structurally uninformative** under any method that ranks by textual features alone, because the text of all N candidates is symmetric with respect to the query.

### 3.3 Values Are Extractable But Unused

The critical observation is that the information needed to resolve analytical constraints — the actual attribute values — **exists in the documents and can be extracted offline**. A financial report saying "营业总收入：12,345,678,901 元" contains the value 12.3B, which can be extracted as a structured fact: `(CompanyA, "total revenue", 12.3B, CNY, 2024-Q1)`. If this fact were available at retrieval time, the MAX query could be resolved by a simple sort — no LLM call required, and only the winning company's chunk needs to be passed to the LLM for confirmation.

Existing RAG architectures discard this opportunity: they retrieve chunks for LLM reading without any pre-evaluation of constraint satisfaction.

---

## 4. Contributions

1. **We identify and formalize the retrieval coverage collapse problem** for analytical queries in long-context RAG, showing that for MAX/MIN queries over N homogeneous documents, existing retrieval methods cannot reduce chunk count below N regardless of the retrieval strategy used.

2. **We propose Constraint-Aware Retrieval Augmentation (CARA)**, a framework that decouples constraint satisfaction from LLM reading by maintaining an offline structured attribute index. For each chunk, we extract typed (entity, attribute, value, unit, temporal_scope) facts that can be evaluated against query constraints at retrieval time, without invoking the LLM.

3. **We design a constraint-aware chunk selection algorithm** that integrates attribute-value signals into the retrieval scoring function. For MAX/MIN queries, the algorithm provably reduces the Pareto-optimal chunk set to O(1); for threshold queries to O(k) where k is the number of satisfying documents; while preserving full semantic coverage for non-analytical queries.

4. **We provide theoretical analysis** showing that the constraint-aware selection reduces expected token cost by a factor of (N−k)/N for threshold queries and (N−1)/N for MAX/MIN queries, where N is the corpus size and k is the number of constraint-satisfying documents, without degrading answer accuracy.

5. **We demonstrate empirically** on the Loong benchmark that CARA achieves X% token reduction on comparison tasks compared to schema-guided retrieval baselines, with Y% improvement in exact match accuracy, establishing a new Pareto frontier on the accuracy–cost tradeoff.

---

## 5. Difficulties

### 5.1 Fact Extraction Reliability
Extracting structured `(entity, attribute, value, unit, temporal_scope)` facts from heterogeneous documents is error-prone. Financial reports mix narrative text with tables; legal documents embed numerical facts in dense legal language. LLM-based extraction may hallucinate values, miss implicit units (e.g., values in thousands without explicit label), or fail to correctly scope temporal references (e.g., "this quarter" without resolving the reference period). Extraction errors propagate to retrieval errors that cannot be corrected by the LLM at read time.

### 5.2 Attribute Alignment Across Documents
The same underlying attribute may be referred to by different names across documents: "总收入", "营业总收入", "revenue", "total operating revenue" may all refer to the same concept. Without attribute normalization, the fact index is fragmented — a query about "total revenue" may miss documents where the attribute is stored under a different name. Building a robust attribute ontology across domains (financial, legal, academic) is non-trivial.

### 5.3 Partial Observability: Not All Values Are Explicit
Some chunks contain implicit values that require inference before comparison: "revenue grew 15% year-over-year" gives the growth rate but not the absolute value. Similarly, legal documents may state "compensation not to exceed ¥500,000" — a bound, not a point value. Constraint satisfaction for these cases cannot be resolved from metadata alone and requires LLM fallback, complicating the decision of when to trust the metadata vs. when to fall back to full reading.

### 5.4 Multi-Entity, Multi-Fact Chunks
A single chunk may contain facts about multiple entities (e.g., a summary table with all companies' revenues). Associating extracted facts with the correct entity — especially when entities share attributes across multiple tables or when a chunk spans a page boundary — requires careful chunking strategy alignment with fact extraction, which is not addressed by standard fixed-size chunking.

### 5.5 Offline Cost vs. Online Savings Tradeoff
Fact extraction is an offline LLM call per chunk. For large corpora with many distinct attributes, this cost can be substantial. The net benefit depends on query volume: if the corpus is queried infrequently, the upfront extraction cost may outweigh the online savings. The paper must characterize the amortization horizon and compare against alternatives (e.g., on-demand extraction).

### 5.6 Graceful Fallback for Non-Analytical Queries
The system must correctly identify which queries have extractable, comparable constraints (MAX/MIN/THRESHOLD) and which do not (open-ended reasoning, entity lookup). For the latter, the fact index is irrelevant and the system must fall back to standard semantic retrieval without introducing latency or accuracy penalties. The boundary between these query types is not always sharp.

---

## 6. Method Design

### 6.1 System Overview

CARA operates in two phases: an **offline indexing phase** that extracts structured facts from the corpus, and an **online retrieval phase** that uses those facts to evaluate constraint satisfaction without LLM reading.

```
Offline:
  Corpus D = {d_1, ..., d_m}
       ↓  chunk + extract
  Fact Index F = {(chunk_id, entity, attribute, value, unit, period)}

Online:
  Query q
       ↓  decompose
  M(q) = (E(q), data_type, operation, constraint C)
       ↓  constraint-aware retrieval
  Selected chunks S(q)   [O(1) for MAX/MIN, O(k) for THRESHOLD]
       ↓  LLM generation
  Answer A
```

### 6.2 Offline: Structured Fact Extraction

For each chunk `C_i`, we run a single LLM extraction call using a schema-constrained prompt:

```
Extract all (entity, attribute, value, unit, temporal_scope) facts from this text.
Schema:
  entity        : the named subject (company name, case ID, paper title)
  attribute     : the quantifiable field name (normalized to canonical form)
  value         : numerical or categorical value (as a float or string)
  unit          : currency / percentage / count / boolean / categorical
  temporal_scope: fiscal year, quarter, date range, or "current"

Output as JSON array. If a fact is implicit or inferrable only with context, mark it with "inferred": true.
```

Facts are stored in an inverted index keyed by (attribute, unit) for fast constraint evaluation at query time. Attribute names are normalized to a canonical ontology using a lightweight embedding similarity lookup (cosine > 0.9 threshold for same-attribute matching).

### 6.3 Online: Constraint-Aware Query Decomposition

We extend standard query decomposition to extract an explicit **constraint predicate** C alongside the extraction meta-query E(q):

```
M(q) = (E(q), data_type, operation o, constraint C)

where C = {
    attribute : canonical attribute name (mapped to fact index key),
    operator  : one of {max, min, rank_asc, rank_desc, ≥, ≤, =, ∈},
    threshold : value (for ≥/≤/=) or None (for max/min/rank)
}
```

Example:
- Query: "请回答'营业总收入'最高的公司是哪一个？"
- M(q) = (E(q)="营业总收入", table, max, C={attr="total_revenue", op=max})

If no constraint predicate is identifiable (non-analytical query), the system falls back to standard semantic retrieval. The presence or absence of a constraint predicate is determined by the query decomposition LLM; if uncertain, it defaults to no-constraint (conservative fallback).

### 6.4 Constraint-Aware Chunk Scoring

We replace the binary presence signal φ(C_i, E(q)) with a **constraint satisfaction score** φ_c(C_i, C):

**For MAX/MIN queries:**
```
Let V_i = fact_index[C.attribute][chunk_i]  (the attribute value in chunk i)
Let V_max = max over all chunks j of fact_index[C.attribute][chunk_j]

φ_c(C_i, C) = 1  if V_i = V_max  (or within top-k for robustness)
             = 0  otherwise
```
This reduces the Pareto-optimal set to a single chunk (the winner).

**For THRESHOLD queries (op ∈ {≥, ≤, =}):**
```
φ_c(C_i, C) = 1  if V_i satisfies C.operator(V_i, C.threshold)
             = 0  otherwise
```
Only chunks satisfying the threshold are included in the Pareto-optimal set.

**For RANK/SORT queries:**
```
φ_c(C_i, C) = rank_score(V_i)  ∈ [0, 1], normalized rank position
```
All chunks are included but ordered by value; the LLM receives them pre-sorted, reducing the reasoning burden.

**For queries without a constraint (φ_c unavailable):**
```
φ_c(C_i, C) := φ_keyword(C_i, E(q))   ← original RAG-Sketch presence signal
```
The system degrades gracefully to standard schema-guided retrieval.

**Semantic dimension ω(C_i, q)** is unchanged (cosine similarity between chunk and query embeddings). The two-dimensional skyline operator is applied to (φ_c, ω) exactly as before.

### 6.5 Fact-Missing Fallback

When a chunk's attribute value is absent from the fact index (extraction missed, or value is implicit), the chunk is assigned a special "unresolved" flag:
- For MAX/MIN: unresolved chunks are included in the Pareto set alongside the top fact-based candidate (conservative: could be the true max)
- For THRESHOLD: unresolved chunks are included if semantic similarity ω exceeds a threshold τ_fallback (configurable)

This ensures that extraction failures degrade gracefully to near-standard retrieval behavior rather than silently dropping relevant chunks.

### 6.6 Set Cover Merging

The set cover chunk merging algorithm (minimizing total token cost while covering all queries) is applied identically to the constrained Pareto-optimal chunk sets. The key difference is that the input Pareto sets are now O(1) per MAX/MIN query rather than O(N), so the set cover problem is significantly smaller, leading to faster optimization and lower total token budgets.

---

## 7. Experiment Plan

### 7.1 Primary Benchmark: Loong (Comparison Task)

**Dataset**: Loong financial + legal comparison queries (300 total; 200 financial, 100 legal)

**Methods compared**:
| Method | Description |
|--------|-------------|
| Long-Context LLM | Full corpus in context (upper bound on accuracy) |
| Standard RAG (Top-K) | Dense retrieval, K ∈ {10, 30, 50} |
| Query Decomposition RAG | RQ-RAG style sub-query retrieval |
| Schema-guided Retrieval | Keyword presence + semantic skyline (RAG-Sketch class) |
| CARA (ours) | Constraint-aware retrieval with fact index |
| CARA w/o fact index | Ablation: constraint-aware scoring without offline extraction |

**Metrics**:
- **Accuracy**: LLM-judged score (0–100) following Loong benchmark protocol
- **Exact Match (EM)**: proportion of queries with score = 100
- **Token cost**: total input tokens to the LLM (retrieval + generation)
- **Cost-accuracy frontier**: Pareto plot of token cost vs. accuracy score

**Primary hypothesis**: CARA achieves higher EM than schema-guided retrieval at equal or lower token cost on financial comparison queries (MAX/MIN and THRESHOLD subtypes).

### 7.2 Ablation Studies

**A1: Constraint type breakdown**
Report accuracy and token cost separately for MAX/MIN, RANK/SORT, and THRESHOLD query types. Expected: largest gain on MAX/MIN (87% theoretical token reduction); smaller or no gain on RANK/SORT.

**A2: Fact extraction quality impact**
Measure extraction recall (fraction of queries where the correct value was extracted) vs. retrieval accuracy. Vary extraction model: GPT-4.1-nano vs. GPT-4o-mini vs. Qwen-2.5-7B-Instruct (local). Quantify how extraction errors propagate to retrieval errors.

**A3: Fallback behavior**
Vary the fraction of chunks with missing facts (simulate extraction failures by randomly masking values). Measure graceful degradation curve: accuracy vs. fact coverage rate.

**A4: Offline cost amortization**
Compare total cost (offline extraction + online retrieval) vs. standard RAG as a function of query volume. Find the break-even query count at which CARA becomes net cheaper.

**A5: Attribute normalization**
Compare: (i) exact string matching for attribute alignment, (ii) embedding similarity, (iii) LLM-based ontology normalization. Measure impact on retrieval recall.

### 7.3 Cross-Domain Generalization

**Legal comparison queries** (100 queries, Loong legal level-2):
- Constraint types differ: categorical (case type), numerical (compensation amount), temporal (judgment date)
- Tests whether fact schema generalizes beyond financial reports

**FinQA / TAT-QA** (optional, if time permits):
- Numerical reasoning over financial tables
- Tests whether the method works when values are in tabular rather than narrative text

### 7.4 Error Analysis

For queries where CARA underperforms the baseline:
- Categorize failures: (a) extraction error, (b) attribute alignment failure, (c) multi-entity chunk confusion, (d) implicit value (requires inference), (e) correct extraction but wrong constraint operator parsing
- This analysis directly informs the difficulty items (Section 5) and guides future work

### 7.5 Latency and Cost Analysis

- **Online latency**: compare query-time latency of CARA vs. baselines (fact index lookup is fast; constraint parsing adds one LLM call)
- **Offline cost**: measure total extraction tokens per corpus; compare to HippoRAG KG construction cost (prior expensive baseline)
- **End-to-end cost**: report total tokens (offline amortized + online) per query at different query volumes
