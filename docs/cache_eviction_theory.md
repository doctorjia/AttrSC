# Lookup-Aligned Cache Eviction for Semantic Caches

## Overview

A semantic cache stores question–answer pairs indexed by dense query
embeddings.  At retrieval time the cache tests each stored entry against the
incoming query through a typed attribute gate (Tier 1) and a cosine similarity
threshold (Tier 2).  Conventional eviction policies — LRU, FIFO, or
content-diversity skylines — are designed for different objectives and do not
account for this two-tier structure.  We propose an **online, lookup-aligned
eviction policy** that scores entries by their empirical utility under the
exact same pipeline used for retrieval.

---

## Problem Statement

Let $\mathcal{C} = \{e_1, \dots, e_N\}$ be the cache with capacity $K < N$.
At eviction time we must select a subset $\mathcal{C}' \subseteq \mathcal{C}$
with $|\mathcal{C}'| = K$ to retain.  The retained set should maximise the
expected hit rate on future queries $q \sim \mathcal{Q}$:

$$
\mathcal{C}^* = \arg\max_{\mathcal{C}' : |\mathcal{C}'| = K}
  \mathbb{E}_{q \sim \mathcal{Q}}\bigl[\mathbf{1}[\text{hit}(q, \mathcal{C}')]\bigr]
$$

where $\text{hit}(q, \mathcal{C}')$ is true iff the two-tier lookup on
$\mathcal{C}'$ returns a cache hit for $q$.

Computing $\mathcal{C}^*$ exactly requires knowing $\mathcal{Q}$, which is
unavailable.  Instead, we maintain per-entry statistics that approximate each
entry's marginal contribution to the hit rate using only the query stream seen
so far.

---

## Two-Tier Lookup Recap

Each entry $e$ carries a set of typed attribute buckets
$\mathcal{B}(e) = \{(t_i, v_i)\}$ and a query embedding
$\mathbf{q}_e \in \mathbb{R}^d$.  Given an incoming query $q$ with sub-goals
$G(q)$ and embedding $\mathbf{q}$:

- **Tier 1** (attribute hard gate): $e$ passes iff its attribute buckets
  structurally match $G(q)$ — entity fuzzy match, time-interval overlap,
  numeric proximity, etc.  Let $\mathbf{1}_1(e, q) \in \{0, 1\}$ denote
  this indicator.

- **Tier 2** (cosine soft match): among Tier-1 passers, select the entry
  with the highest cosine score
  $s(e, q) = \langle \hat{\mathbf{q}}_e, \hat{\mathbf{q}} \rangle$
  and declare a hit iff $s \geq \tau$.

The probability that entry $e$ contributes to a hit can thus be decomposed as:

$$
P(\text{hit via } e) \approx
  \underbrace{P(\mathbf{1}_1(e,q)=1)}_{\text{Tier-1 pass rate}}
  \times
  \underbrace{\mathbb{E}[s(e,q) \mid \mathbf{1}_1(e,q)=1]}_{\text{mean Tier-2 cosine}}
$$

---

## Online Statistics

We maintain two lightweight counters on every entry $e$, updated at each
`lookup` call as a zero-overhead by-product of the existing cosine computation:

$$
n_e \;\leftarrow\; n_e + 1 \quad \forall\, e \in \text{Tier-1 passers}
$$

$$
S_e \;\leftarrow\; S_e + s(e, q) \quad \forall\, e \in \text{Tier-1 passers}
$$

and a global counter $L$ incremented once per lookup call.  The empirical
estimates are then:

$$
\widehat{r}_1(e) = \frac{n_e}{L}, \qquad
\widehat{\mu}_2(e) = \frac{S_e}{n_e}
$$

For cold entries ($n_e = 0$) both quantities are initialised to $0.5$ (neutral
prior).

---

## Eviction Score

We define the **eviction score** $\sigma(e) \in [0, \infty)$ as a sum of four
terms; entries with the **lowest** score are evicted first:

$$
\sigma(e) \;=\;
  \underbrace{\widehat{r}_1(e) \cdot \widehat{\mu}_2(e)}_{\text{utility}}
  \;\times\;
  \underbrace{e^{-\lambda \,\Delta t_e /\,(1 + \ln(1+h_e))}}_{\text{recency}}
  \;+\;
  \underbrace{\gamma \cdot \max_{t \in \mathcal{T}(e)} \rho(t)}_{\text{diversity}}
  \;+\;
  \underbrace{\delta \cdot \mathbf{1}[e \in \mathcal{O}]}_{\text{priority}}
$$

where:

| Symbol | Definition |
|---|---|
| $\widehat{r}_1(e) = n_e / L$ | empirical Tier-1 pass rate |
| $\widehat{\mu}_2(e) = S_e / n_e$ | mean Tier-2 cosine score |
| $\Delta t_e$ | time since last hit |
| $h_e$ | total hit count |
| $\lambda$ | recency decay rate (default $10^{-4}$) |
| $\mathcal{T}(e)$ | set of attribute types covered by $e$ |
| $\rho(t) = 1 - |\{e' \in \mathcal{C} : t \in \mathcal{T}(e')\}| / |\mathcal{C}|$ | rarity of type $t$ in cache |
| $\gamma$ | diversity weight (default $0.2$) |
| $\mathcal{O}$ | set of "original" (manually-injected) entries |
| $\delta$ | priority bonus (default $1.0 > \max(\text{utility} \times \text{recency})$) |

**Utility** measures how reliably entry $e$ participates in the lookup process.
**Recency** down-weights entries not recently accessed, with hit-count
dampening analogous to LRU-K.  **Diversity** provides a light bonus to entries
covering rare attribute types, preventing the cache from becoming homogeneous
and thus blind to entire classes of queries at Tier 1.  **Priority** ensures
manually-curated entries survive under capacity pressure from derived entries.

---

## Algorithm

```
Algorithm: Lookup-Aligned Eviction

Input:  cache C, capacity K, global counter L
Output: updated cache C with |C| = K

Procedure LOOKUP(q):
    candidates ← {e ∈ C : TIER1_PASS(e, q)}          // attribute hard gate
    L ← L + 1
    q̂ ← q / ‖q‖
    for e in candidates do
        ê ← q_e / ‖q_e‖
        s ← ê · q̂                                     // cosine (already needed)
        e.n  ← e.n + 1                                 // Tier-1 pass count
        e.S  ← e.S + s                                 // cumulative cosine
    end for
    e* ← argmax_{e ∈ candidates} (e.S / e.n)
    if e*.S / e*.n ≥ τ then return HIT(e*)
    else return MISS

Procedure EVICT(C, K):
    if |C| ≤ K then return C
    // precompute type rarities in O(|C|)
    for each type t do
        count[t] ← |{e ∈ C : t ∈ T(e)}|
    end for
    // score all entries
    for e in C do
        r̂₁ ← e.n / max(L, 1)          [or 0.5 if e.n = 0]
        μ̂₂ ← e.S / max(e.n, 1)        [or 0.5 if e.n = 0]
        recency ← exp(−λ · Δt_e / (1 + ln(1 + h_e)))
        rarity  ← max_{t ∈ T(e)} (1 − count[t] / |C|)
        bonus   ← δ if e ∈ O else 0
        σ(e)    ← r̂₁ · μ̂₂ · recency + γ · rarity + bonus
    end for
    // evict lowest-scored entries
    sort C by σ ascending
    return C[|C|−K :]                  // retain top-K
```

---

## Properties

**Correctness alignment**: the utility term $\widehat{r}_1 \cdot \widehat{\mu}_2$
is a consistent estimator of $P(\text{Tier-1 pass}) \times \mathbb{E}[s \mid
\text{Tier-1 pass}]$, which upper-bounds the per-entry contribution to hit
probability (the actual hit requires additionally $s \geq \tau$, which is a
deterministic threshold on the same quantity).

**Online complexity**: each `LOOKUP` call adds $O(|\text{candidates}|)$ writes,
where $|\text{candidates}| \ll |\mathcal{C}|$ in practice due to Tier-1
filtering.  `EVICT` runs in $O(|\mathcal{C}| \log |\mathcal{C}|)$ and is
called only when $|\mathcal{C}|$ exceeds $K$.

**Cold-start robustness**: the neutral prior $\widehat{r}_1 = \widehat{\mu}_2
= 0.5$ gives new entries score $0.25 \times \text{recency} + \text{diversity}
+ \text{priority}$, which is roughly mid-range.  New entries are neither
immediately evicted nor permanently protected.

**Type diversity guarantee**: if a type $t$ has only one remaining entry in
$\mathcal{C}$, its rarity $\rho(t) = 1 - 1/|\mathcal{C}| \to 1$, and its
diversity bonus approaches $\gamma$.  Combined with even moderate utility, this
makes it highly unlikely to be the lowest-scored entry, preventing the cache
from becoming entirely blind to queries of type $t$ at Tier 1.
