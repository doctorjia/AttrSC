# AttrHC v2: Attribute-Sensitive Historical Cache with Typed Skyline Retrieval

> **Status:** Approved for implementation  
> **Date:** 2026-05-18  
> **Supersedes:** `2026-05-13-attrhc-p0-design.md` (eviction-based skyline, now deprecated)  
> **Reference paper:** "Skyline Retrieval meets Set-Cover Chunk Merging: A Cost-Effective RAG-Sketch for Long-Context LLM QA", Zhu et al., SIGMOD 2026

---

## 1. Motivation and Conceptual Correction

The v1 design misused the skyline operator as a **cache eviction mechanism**: background maintenance that evicted entries dominated in a 4-dim feature space. This is wrong.

The paper's skyline is a **per-query retrieval mechanism**: at lookup time, for each incoming query, it selects Pareto-optimal cached entries in a dual-dimensional (presence × semantic) space. Eviction is a completely separate concern.

**v2 corrects this by separating two independent problems:**

| Problem | v1 (wrong) | v2 (correct) |
|---------|------------|--------------|
| Which cached entries best serve this query? | Not addressed (all candidates) | Per-type Skyline Retrieval |
| Which entries to remove when cache is full? | Pareto dominance over φ-vectors | Confidence-weighted LRU |

Additionally, v2 introduces **per-attribute-type specialization**: instead of a single (φ, ω) pair, each AttrType has a semantically meaningful φ definition, giving the system its "attribute-sensitive" property.

---

## 2. System Overview

### 2.1 Correspondence to Paper Constructs

| Paper (RAG-Sketch) | AttrHC v2 |
|---|---|
| Document corpus D | Historical cache H |
| Chunk C_i | Cache entry E_i |
| Extraction meta-query E(q) | Sub-goal g_k = (τ_k, v_k, emb_k) |
| φ(C_i, E(q)) ∈ {0,1} binary | φ_τ(E_i, g_k) ∈ [0,1] continuous, per-type |
| ω(C_i, q) ∈ [0,1] semantic | ω(E_i, q) ∈ [0,1] query embedding cosine |
| Token cost T(C_i) | Answer token length T(E_i) |
| Pareto-optimal chunk set S(q) | Per-type Pareto-optimal entry set S_τ(g_k) |
| Set-Cover Chunk Merging (per-batch) | Greedy Batch Cache Merge (per-batch) |

### 2.2 Pipeline

```
Batch Q = {q_1, ..., q_N} arrives
    │
    ▼
[Step 1] Parallel Query Decomposition
    q_j → M(q_j) = {g_{j,1}, ..., g_{j,K_j}}
    Each g_{j,k} = (τ_k ∈ {ENTITY,TIME,NUMERIC,GEO,CATEGORY}, v_k, emb_k)
    │
    ▼
[Step 2] Per-type Skyline Retrieval  (parallel per AttrType)
    For each (j,k): S(j,k) ← Pareto_optimal(H, g_{j,k}, q_j)
    │
    ▼
[Step 3] Greedy Batch Cache Merge
    M ← greedy_set_cover({S(j,k)}, cost=T(answer_tokens))
    │
    ├─── [HIT] Serve from M; entries in M get .touch() + confidence update
    │
    └─── [MISS] Full RAG for uncovered (j,k) pairs
             │
             ▼
         [Step 4] Async Write-back
             new entries → AttrSkylineIndex
             if len(H) > capacity: evict by confidence-weighted LRU
```

---

## 3. Formal Definitions

### Definition 1: Query Decomposition (inherited from v1)

Given query q, decompose into:
```
M(q) = {g_1, ..., g_K}
g_k = (τ_k, v_k, emb_k)
```
where τ_k ∈ {ENTITY, TIME, NUMERIC, GEO, CATEGORY}, v_k is the attribute value, and emb_k is the embedding produced by the type-specific encoder.

### Definition 2: Per-type Attribute Presence Dimension φ_τ

For cache entry E_i and sub-goal g_k of type τ:

**ENTITY / CATEGORY / GEO:**
```
φ_τ(E_i, g_k) = max_{p ∈ E_i.buckets[τ]} cosine(p.embedding, emb_k)   ∈ [0, 1]
```
Falls back to 0.0 if E_i.buckets[τ] is empty.

**TIME:**
```
φ_TIME(E_i, g_k) = |[t_a, t_b] ∩ [t_c, t_d]| / |[t_a, t_b] ∪ [t_c, t_d]|   (Jaccard overlap)
```
where [t_a, t_b] = E_i's time range and [t_c, t_d] = g_k's time range. Falls back to 0 if either range is empty.

**NUMERIC:**
```
φ_NUMERIC(E_i, g_k) = 1 / (1 + |v_k - E_i.numeric_val| / scale)   ∈ (0, 1]
```
where `scale` is the dataset-specific normalization constant (configurable, default = IQR of numeric values seen so far).

### Definition 3: Semantic Dimension ω (type-agnostic)

```
ω(E_i, q) = cosine(E_i.query_embedding, encode(q))   ∈ [0, 1]
```
(mapped from [-1,1] via (x+1)/2)

**Score plateau** (from paper §3.3): discretize ω into B=10 equal bins. All entries within the same bin share the same ω rank, preventing minor similarity differences from eliminating valuable entries.

### Definition 4: Per-type Dominance Relation ≻_τ

For entries E_i, E_j and sub-goal g_k of type τ:
```
E_i ≻_τ E_j  iff  φ_τ(E_i, g_k) ≥ φ_τ(E_j, g_k)
                   AND ω(E_i, q) ≥ ω(E_j, q)
                   AND at least one inequality is strict
```

### Definition 5: Per-type Pareto-Optimal Set

```
S_τ(g_k, q) = { E_i ∈ H | τ(E_i) covers τ,  ∄ E_j : E_j ≻_τ E_i }
```

**Lemma (inherited from paper Lemma 3.4):** φ_τ and ω are orthogonal — φ_τ(E_i, g_k) = 0 does not imply ω(E_i, q) = 0. An entry may be semantically relevant (high ω) even if it has no direct attribute match (low φ), e.g., a paraphrase of the entity. The 2D skyline retains both.

### Definition 6: Coverage Predicate

Entry E_i covers (j, k) iff:
```
covers(E_i, j, k) = φ_τ(E_i, g_{j,k}) ≥ θ_τ  AND  ω(E_i, q_j) ≥ θ_ω
```
with type-specific thresholds θ_τ (default: 0.5 for all types) and global threshold θ_ω (default: 0.7).

### Definition 7: Batch Cache Merge Problem (Problem M)

Given batch Q = {q_j} with sub-goals {g_{j,k}}, and candidate set:
```
L = ⋃_{j,k} S_τ(g_{j,k}, q_j)
```

**Objective:**
```
min   Σ_{E_i ∈ M} T(E_i)
M ⊆ L

s.t.  ∀ j, ∀ k ∈ [K_j],  ∃ E_i ∈ M : covers(E_i, j, k)
```
where T(E_i) = token length of E_i.answer.

**Theorem (inherited from Theorem 3.8):** Problem M is NP-hard (reduction from Weighted Set Cover).

---

## 4. Algorithms

### Algorithm 1: Per-type Skyline Retrieval

```python
def skyline_retrieve(H: Cache, g_k: SubGoal, q: Query, B: int = 10) -> List[CacheEntry]:
    τ = g_k.attr_type
    candidates = H.index[τ].candidates(g_k)  # ANN for text types, range for TIME/NUMERIC

    # Compute (φ_τ, ω_binned) for each candidate
    scored = []
    for E_i in candidates:
        phi = compute_phi(τ, E_i, g_k)
        omega = cosine_to_01(E_i.query_embedding, encode(q))
        omega_bin = int(omega * B) / B  # score plateau: discretize
        scored.append((E_i, phi, omega_bin))

    # 2D Pareto filter
    pareto = []
    for (E_i, phi_i, omega_i) in scored:
        dominated = any(
            phi_j >= phi_i and omega_j >= omega_i and (phi_j > phi_i or omega_j > omega_i)
            for (E_j, phi_j, omega_j) in scored if E_j is not E_i
        )
        if not dominated:
            pareto.append(E_i)

    return pareto
```

**Complexity:** O(|candidates|²) for Pareto filter — acceptable for small candidate sets. For large caches, use monotone scan (sort by φ desc, sweep ω).

### Algorithm 2: Greedy Batch Cache Merge

```python
def greedy_batch_merge(
    sub_goals: List[Tuple[int, int, SubGoal]],  # (j, k, g_{j,k})
    skyline_sets: Dict[Tuple[int,int], List[CacheEntry]],
    all_pairs: Set[Tuple[int,int]],
) -> List[CacheEntry]:

    L = {E for S in skyline_sets.values() for E in S}
    covered = set()
    M = []

    while covered != all_pairs and L:
        # G(E_i) = |uncovered pairs covered by E_i| / T(E_i)
        best = max(L, key=lambda E: len(covers_set(E) - covered) / max(1, token_len(E)))
        newly_covered = covers_set(best) - covered
        if not newly_covered:
            break
        M.append(best)
        covered |= newly_covered
        L.discard(best)

    return M
```

**Approximation ratio (inherited from Theorem 3.9):**
```
E[ALG] ≤ H(N · K̄) / p_min · OPT
```
where H(n) = Σ 1/i = Θ(log n) is the harmonic number, p_min is the minimum LLM answering probability given sufficient evidence, N·K̄ is total (query, sub-goal) pairs in the batch.

---

## 5. Data Structures

### 5.1 AttrSkylineIndex

```python
@dataclass
class AttrSkylineIndex:
    entity_index:   EmbeddingANNIndex    # HNSW or flat, for φ_ENTITY/GEO/CATEGORY
    time_index:     IntervalTree         # augmented for time overlap φ_TIME
    numeric_index:  SortedList           # for proximity φ_NUMERIC
    geo_index:      EmbeddingANNIndex    # reuse entity-style ANN for geo embeddings
    category_index: EmbeddingANNIndex

    def candidates_for(self, g_k: SubGoal, top_k: int = 100) -> List[CacheEntry]:
        """Return top-k candidates for sub-goal g_k by type-specific retrieval."""
        ...
```

For MVP, the ANN indexes can be flat (brute-force cosine) since cache size ≤ 10K entries. Upgrade to HNSW when benchmarking at scale.

### 5.2 CacheEntry (additions over v1)

```python
@dataclass
class CacheEntry:
    # ... existing fields ...
    answer_token_len: int           # T(E_i) for set-cover cost
    time_range: Tuple[float, float] | None  # for φ_TIME
    numeric_val: float | None        # for φ_NUMERIC
    numeric_scale: float             # normalization for φ_NUMERIC
```

### 5.3 Confidence-weighted LRU Eviction

```python
def eviction_priority(E_i: CacheEntry, now: float, alpha: float = 0.3) -> float:
    """Lower score → evict first."""
    age = now - E_i.last_hit_at
    return -age + alpha * E_i.confidence * LAMBDA
```

Eviction triggers when `len(H) > max_capacity`. The entry with the lowest `eviction_priority` is removed. This is entirely independent of retrieval.

---

## 6. Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_capacity` | 1000 | Maximum number of cache entries |
| `theta_tau` | 0.5 | Minimum φ_τ for an entry to cover a sub-goal |
| `theta_omega` | 0.7 | Minimum ω for an entry to cover a sub-goal |
| `score_plateau_bins` | 10 | Number of ω bins for score plateau |
| `eviction_alpha` | 0.3 | Weight of confidence boost in LRU eviction |
| `batch_size` | 16 | Number of queries processed together in one merge pass |
| `numeric_scale` | IQR | Normalization constant for φ_NUMERIC |
| `ann_top_k` | 100 | Number of ANN candidates retrieved per sub-goal before Pareto filter |

---

## 7. Ablation Study Design

Four variants for controlled evaluation:

| Variant | φ definition | ω | Set-Cover |
|---------|-------------|---|-----------|
| **Full (v2)** | Per-type φ_τ | cosine + plateau | Greedy batch merge |
| **Uniform-φ** | Single cosine φ (like paper) | cosine + plateau | Greedy batch merge |
| **No-plateau** | Per-type φ_τ | raw cosine | Greedy batch merge |
| **Online** | Per-type φ_τ | cosine + plateau | Per-query greedy (no batch) |

---

## 8. Evaluation Plan

**Datasets:** HotpotQA (multi-hop, stable factual), CRAG (time-sensitive), PopQA (entity-focused)

**Metrics:**
- F1, EM (answer quality)
- Cache hit rate (how often merge covers ≥1 sub-goal per query)
- Full cover rate (how often all sub-goals are covered from cache)
- Total LLM calls saved vs no-cache baseline
- Batch merge token cost ratio: Σ T(M) / Σ T(naive per-query)

**Key hypotheses:**
- H1: Per-type φ_τ improves attribute-specific recall over uniform φ (Uniform-φ ablation)
- H2: Score plateau prevents over-filtering in high-similarity query clusters (No-plateau ablation)
- H3: Batch merge reduces LLM calls more than per-query greedy (Online ablation)

---

## 9. Key Differences from v1

| Aspect | v1 | v2 |
|--------|----|----|
| Skyline role | Background eviction | Per-query retrieval |
| φ definition | Geometric mean of 3 semantic signals | Type-specific similarity (5 types) |
| Dimensionality | 4-dim task_phi vector | 2D per (entry, sub-goal) pair |
| Batch processing | Not supported | First-class: greedy merge across queries |
| Eviction | Pareto dominance in φ-space | Confidence-weighted LRU |
| Theoretical guarantee | None | H(n)/p_min approximation ratio (from paper) |
| Academic novelty | Ad hoc metrics | Formal extension of RAG-Sketch to typed attributes |
