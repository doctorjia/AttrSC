# Typed AND-Filtered Retrieval for Attribute-Enriched Document Collections

## Overview

Standard dense retrieval ranks documents by a single semantic similarity score
$\text{cosine}(\mathbf{q}, \mathbf{d})$.  This is well-suited for topical
relevance but is blind to structured constraints: a query asking about
*"Apple's revenue in Q3 2023"* scores similarly against a document about
Apple's 2019 financials and one about its 2023 results, because the year
difference is not well captured in embedding space.

AttrSC enriches each document offline with typed attribute annotations
(entities, time ranges, numeric values, geo locations) extracted via spaCy NER
and regex.  Given these annotations, retrieval should exploit the structured
information directly.  We propose a **Typed AND-Filtered Retrieval** method
that mirrors the two-tier structure used in AttrSC's cache lookup.

---

## Document Enrichment

Let $D$ be the document collection.  Each document $d \in D$ carries:

- $\mathbf{d} \in \mathbb{R}^n$ — dense text embedding
- $\mathcal{E}(d)$ — set of entity embeddings $\{\mathbf{e}_i\}$ and names $\{s_i\}$
- $\mathcal{T}(d)$ — set of time intervals $\{(t^-_j, t^+_j)\}$ (Unix timestamps)
- $\mathcal{N}(d)$ — set of numeric values $\{v_k\}$
- $\mathcal{G}(d)$ — set of geo embeddings $\{\mathbf{g}_l\}$ and names $\{r_l\}$

These are populated offline by a rule-based enricher with no LLM calls,
at $O(|d|)$ per document.

---

## Query Sub-Goal Decomposition

A query $q$ is decomposed into a set of typed sub-goals
$G(q) = \{g_1, \dots, g_m\}$, where each $g_i$ has a type
$\tau(g_i) \in \{\texttt{ENTITY}, \texttt{TIME}, \texttt{NUMERIC}, \texttt{GEO}, \texttt{SEMANTIC}\}$
and a structured value (entity name/embedding, time range, numeric value, etc.).

---

## Retrieval Pipeline

Retrieval proceeds in three stages:

### Stage 1 — Semantic Pre-Filter

Compute $\omega(d, q) = \langle \hat{\mathbf{d}}, \hat{\mathbf{q}} \rangle$
for all $N$ documents via a single BLAS matrix multiply.  Retain the top
$N_\text{pre} = \max(4 \cdot k, 40)$ documents by $\omega$ as the candidate
set $\mathcal{D}_\text{pre}$.  This ensures every returned document is
semantically relevant to $q$ and collapses the $O(N^2)$ typed matching to
$O(N_\text{pre})$.

### Stage 2 — Typed AND-Filter

For each candidate $d \in \mathcal{D}_\text{pre}$, check whether $d$ satisfies
every **typed** sub-goal in $G(q)$ (i.e., all goals except
$\texttt{SEMANTIC}$):

$$
\text{pass}(d, q) = \bigwedge_{g_i \in G(q),\; \tau(g_i) \neq \texttt{SEMANTIC}}
  \text{match}(d, g_i)
$$

The per-type match predicates are:

**ENTITY / GEO:**
$$
\text{match}(d, g_i) =
\begin{cases}
  \max_{\mathbf{e} \in \mathcal{E}(d)} \langle \hat{\mathbf{e}}, \hat{\mathbf{g}}_i \rangle \geq \theta_e & \text{if embeddings available} \\
  \exists\, s \in \mathcal{E}(d) : g_i.\text{name} \subseteq s \;\text{(fuzzy)} & \text{otherwise}
\end{cases}
$$

**TIME** (Jaccard interval overlap):
$$
\text{match}(d, g_i) = \max_{(t^-, t^+) \in \mathcal{T}(d)}
  J\bigl([t^-, t^+],\; [g_i.\text{start}, g_i.\text{end}]\bigr) \geq \theta_t
$$
where $J([a,b],[c,d]) = \frac{\max(0,\,\min(b,d)-\max(a,c))}{\max(b,d)-\min(a,c)}$.
For point-in-time goals, containment ($t^- \leq g_i.\text{start} \leq t^+$) is used instead.

**NUMERIC** (proximity):
$$
\text{match}(d, g_i) = \min_{v \in \mathcal{N}(d)} |v - g_i.\text{value}| \leq \epsilon
$$

The AND semantics means a document must satisfy **all** typed constraints to
pass.  This mirrors the Tier-1 hard gate in cache lookup, where a cache entry
must satisfy all typed sub-goals of the query.

**Fallback:** If $G(q)$ contains only $\texttt{SEMANTIC}$ sub-goals (no typed
constraints), the filter passes all $\mathcal{D}_\text{pre}$ candidates (the
constraint set is vacuously satisfied).

### Stage 3 — Cosine Re-rank and Backfill

Let $\mathcal{D}_\text{pass} = \{d \in \mathcal{D}_\text{pre} : \text{pass}(d, q)\}$.
Sort $\mathcal{D}_\text{pass}$ by $\omega(d, q)$ descending and return the top
$k$ documents.

If $|\mathcal{D}_\text{pass}| < k$, backfill from
$\mathcal{D}_\text{pre} \setminus \mathcal{D}_\text{pass}$ by $\omega$ rank
until $k$ documents are returned.  This ensures the LLM always receives a full
context even when the typed constraints are strict.

---

## Algorithm

```
Algorithm: Typed AND-Filtered Retrieval

Input:  query q with sub-goals G(q), document corpus D, top-k k
Output: ranked list of k documents

// Stage 1: semantic pre-filter
q̂ ← q / ‖q‖
for each d ∈ D do
    ω(d) ← d̂ · q̂                         // single BLAS call over all D
end for
D_pre ← top-N_pre documents by ω         // N_pre = max(4k, 40)

// Stage 2: typed AND-filter
typed_goals ← {g ∈ G(q) : τ(g) ≠ SEMANTIC}
D_pass ← {}
for each d ∈ D_pre do
    pass ← true
    for each g ∈ typed_goals do
        if not match(d, g) then
            pass ← false; break
        end if
    end for
    if pass then D_pass ← D_pass ∪ {d}
end for

// Stage 3: cosine re-rank with backfill
sort D_pass by ω(d) descending
result ← D_pass[:k]
if |result| < k then
    D_rest ← D_pre \ D_pass, sorted by ω descending
    result ← result + D_rest[:k - |result|]
end if
return result
```

---

## Complexity

| Stage | Time | Notes |
|---|---|---|
| Semantic pre-filter | $O(N \cdot n)$ | BLAS matmul, $n$ = embedding dim |
| Typed AND-filter | $O(N_\text{pre} \cdot m)$ | $m$ = number of typed sub-goals |
| Cosine re-rank | $O(N_\text{pre} \log N_\text{pre})$ | sort |
| **Total** | $O(N \cdot n + N_\text{pre} \cdot m)$ | dominated by Stage 1 |

Since $N_\text{pre} \ll N$ in practice (e.g., 40 vs 10,000), the typed
matching adds negligible overhead over dense retrieval.

---

## Relationship to Cache Lookup

The two-stage structure directly mirrors AttrSC's two-tier cache lookup:

| | Cache Lookup | Document Retrieval |
|---|---|---|
| **Tier 1 / Stage 2** | Attribute hard gate: typed sub-goal match vs cache entry attributes | Typed AND-filter: typed sub-goal match vs document attributes |
| **Tier 2 / Stage 3** | Cosine soft match: best cosine ≥ τ | Cosine re-rank: top-k by cosine |
| **Fallback** | `NONE` → full RAG | Backfill from pre-filter by cosine |

This symmetry means the same sub-goal decomposition and typed match logic
drives both cache hit/miss decisions and document selection for RAG context,
ensuring consistency between the two retrieval paths.

---

## Comparison to Skyline Retrieval

The prior approach, Skyline Retrieval, ranked documents by a three-signal
Pareto skyline ($\omega$, $\phi_\text{attr}$, $\phi_\text{pres}$).  The Pareto
objective preserves documents that are non-dominated across all three
dimensions, which is appropriate when diversity of coverage is the goal (e.g.,
filling a content index).  For RAG, however, the goal is to find the most
relevant documents for a specific query — not to maintain diversity.  The AND
semantics of Typed AND-Filtered Retrieval directly operationalizes the query's
structured constraints, yielding a principled replacement that:

1. Eliminates $\phi_\text{pres}$ (substring matching redundant after enrichment)
2. Replaces Pareto multi-objective optimisation with a single ranked list
3. Guarantees that returned documents satisfy all typed constraints of the query
4. Maintains a dense cosine fallback for queries with no typed sub-goals
