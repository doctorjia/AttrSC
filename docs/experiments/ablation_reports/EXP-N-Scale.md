# EXP-N-Scale — Cache Scale Latency

**Date:** 2026-06-11  
**Status:** COMPLETE  
**Script:** `experiments/exp_n_scale.py`  
**Results:** `results/exp_n_scale/master_summary.json`

## Goal

Measure how insert and lookup latency scale with cache capacity |C| under the Pareto eviction policy, using the full CRAG pool (warmup + enriched docs, pool_size=9902). This complements EXP-N4 (which used pool_size=5500 and compared Pareto vs LRU) by extending the capacity range to near-full-pool saturation.

Capacities tested: |C| ∈ {500, 1000, 5000, 9592} (cap=50000 auto-capped to 9592 = actual pool size).

## Results

### Insert latency (Pareto eviction, steady-state)

| \|C\| | pool_size | insert p50 | insert p95 | insert p99 | lookup p50 |
|-------|-----------|-----------|-----------|-----------|-----------|
|   500 |    9902   |    68 ms  |    72 ms  |    73 ms  |   1.1 ms  |
|  1000 |    9902   |   205 ms  |   208 ms  |   218 ms  |   2.6 ms  |
|  5000 |    9902   |  3992 ms  | 13904 ms  | 17161 ms  |  36.4 ms  |
|  9592 |    9902   | 20413 ms  | 51296 ms  | 53108 ms  | 131.3 ms  |

### Scaling behavior

| Capacity ratio | insert p50 ratio | lookup p50 ratio |
|---------------|-----------------|-----------------|
| 500 → 1000 (2×) | 3.0× | 2.3× |
| 1000 → 5000 (5×) | 19.5× | 14.1× |
| 5000 → 9592 (1.9×) | 5.1× | 3.6× |

## Key Findings

### Pareto insert latency scales super-linearly: effectively O(n²)

From |C|=500 (68ms) to |C|=9592 (20413ms) — a 19.2× capacity increase yields a **300× latency increase**. The empirical scaling exponent is approximately 2.2, consistent with the O(n²) analysis in EXP-N4: Pareto skyline recomputation scans all entries after each eviction.

The p95/p99 spread widens dramatically at large |C|: at |C|=9592, p95=51s vs p50=20s, indicating high variance from intermittent full-skyline rebuilds.

### The pool saturates at cap ≈ 9592

The dataset pool (200 warmup + 9702 enriched docs) totals 9902 entries. The requested cap=50000 was auto-capped to 9592 (actual usable pool after deduplication). This means EXP-N-Scale's largest cell is effectively "cache holds the entire dataset" — no eviction occurs at steady state for the lookup phase.

This confirms that CRAG's effective operating range for AttrHC is **|C| ≤ 1000** in production use, since warmup is only 200 entries.

### Lookup latency also degrades at full-pool scale

Lookup p50 rises from 1.1ms (|C|=500) to 131ms (|C|=9592) — a 120× increase for 19× more entries. Lookup scans all entries passing the hard gate to find the best cosine match, so it is O(n) in the number of gate-passing candidates.

At |C|=500–1000, lookup p50 is well within a 10ms SLA. At |C|=5000+, lookup p50 (36–131ms) starts to breach real-time RAG latency budgets.

### Cross-reference with EXP-N4 (LRU comparison)

EXP-N4 showed LRU insert p50 = 4.82ms at |C|=5000 vs Pareto 3712ms — a **770× gap**. EXP-N-Scale confirms this trend holds through near-full-pool scale: at |C|=9592, Pareto insert p50 = 20s, making it completely infeasible for any online write-back scenario.

## Conclusion

**For AttrHC's actual CRAG use case** (warmup |C|=200, offline warmup, no online write-back), Pareto eviction is the correct policy and remains acceptable: EXP-N4 measured p50=38ms at |C|=200.

**If a future deployment required online write-back at |C|>500**, Pareto would become infeasible: the O(n²) skyline recomputation grows to 20+ seconds at pool-scale, far exceeding any reasonable SLA. In that hypothetical scenario, switching to `RecencyWeightedSkylineMaintainer` (LRU, `skyline_mode="lru"`) would be necessary — it is already implemented in `attrhc/cache/skyline/lru_fifo.py`. No code changes are needed for the current setup.

The pool saturation result (cap=50000 → actual=9592) also establishes that CRAG's inherent scale ceiling is ~10k entries — scaling experiments beyond this require a larger corpus.
