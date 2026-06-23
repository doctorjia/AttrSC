# AttrHC Experiment Plan

> **Created:** 2026-05-18  
> **Status:** In progress — pilot on 200 queries done; full-scale pending GPU upgrade

---

## Background

The AttrHC v2 system implements per-attribute-type Pareto skyline retrieval + greedy batch set-cover merging, faithful to Zhu et al. SIGMOD 2026 ("Skyline Retrieval meets Set-Cover Chunk Merging"). This document tracks the experimental validation plan.

**Current infrastructure:**
- Server: 2× Tesla T4 (15GB each), Xeon Platinum 8255C @ 2.5GHz, 156GB RAM
- LLM: `qwen2.5:7b-instruct` via Ollama on port 6388
- Decomp LLM: `qwen2.5:1.5b-instruct`
- Throughput: ~28s/query (cache-off), ~14s/query (cache-on with hits)
- Full HotpotQA (7405 queries) estimated at ~57h/run on current hardware

**Recommended upgrade before full-scale runs:** Replace Ollama with vLLM (continuous batching, 3–5× throughput on same GPU), or rent A100 40GB + vLLM (~10× throughput, ~6h/run).

---

## Completed Experiments

### E0: HotpotQA Pilot — Cache ON vs Cache OFF (n=200)

**Command:**
```bash
# Cache OFF
python -m experiments.exp1_e2e --dataset hotpotqa --limit 200 \
  --cache off --warmup-strategy none --window-size 50 \
  --base-url http://127.0.0.1:6388/v1 --out results/exp1

# Cache ON (pareto mode, cold start)
python -m experiments.exp1_e2e --dataset hotpotqa --limit 200 \
  --cache on --warmup-strategy none --window-size 50 \
  --skyline-mode pareto --base-url http://127.0.0.1:6388/v1 --out results/exp1
```

**Results:**

| Metric | Cache OFF | Cache ON (pareto) | Δ |
|--------|-----------|-------------------|---|
| n | 200 | 200 | — |
| EM | 0.000 | 0.035 | +0.035 |
| F1 | 0.1354 | 0.1416 | **+0.006** |
| ASR | 0.857 | 0.549 | −0.308 ⚠️ |
| HCVR | 0.676 | 0.419 | −0.257 ⚠️ |
| Cache hit rate | 0% | 26.5% | — |
| `cache_all` | 0 | 0 (0%) | — |
| `cache_partial` | 0 | 53 (26.5%) | — |
| Latency P50 | 25.8s | **12.6s** | −51% |
| Latency P95 | 53.0s | **27.3s** | −49% |
| Latency mean | 28.1s | **14.3s** | −49% |

**Per-state quality (Cache ON):**

| State | n | F1 | ASR | P50 |
|-------|---|----|-----|-----|
| `cache_partial` | 53 | **0.018** | 0.032 | 14.1s |
| `cache_none` | 147 | 0.186 | 0.735 | 12.0s |

**Per-window evolution (Cache ON, window=50):**

| Window | F1 | Hit rate | Cache size |
|--------|----|----------|-----------|
| 0–49 | 0.152 | 20% | 24 |
| 50–99 | 0.117 | 24% | 49 |
| 100–149 | 0.154 | 32% | 68 |
| 150–199 | 0.143 | 30% | 88 |

**Key findings:**
1. ✅ Overall F1 not degraded (Δ = +0.006, within noise)
2. ✅ Latency reduced by ~49% (2× speedup)
3. ⚠️ `cache_partial` hits have very low quality (F1 = 0.018 vs 0.186 for misses)
4. ⚠️ ASR drops −0.308: cached evidence has poor support for new queries
5. No `cache_all` hits in 200 queries — the multi-hop nature of HotpotQA makes full coverage rare at cold start

**Interpretation:** The pareto-mode cache reduces latency significantly without overall quality degradation, but partial cache hits hurt individual query quality. This motivates the v2 typed skyline: per-type φ_τ should reduce false-positive partial hits by requiring stronger attribute-type-specific matching before serving from cache.

**Output files:**
- `results/exp1/hotpotqa/summary_off.json`
- `results/exp1/hotpotqa/summary_on_none.json`
- `results/exp1/hotpotqa/per_query_on_none.jsonl`
- `results/exp1/hotpotqa/windows_on_none.jsonl`

---

## Planned Experiments

### E1: HotpotQA Full Scale — Cache ON vs OFF (n=7405)

**Goal:** Confirm E0 findings at full scale; get statistically reliable hit rates and quality metrics.

**Prerequisite:** GPU upgrade or vLLM deployment (see §Infrastructure below).

**Commands:**
```bash
# Cache OFF — baseline
python -m experiments.exp1_e2e --dataset hotpotqa --limit 7405 \
  --cache off --warmup-strategy none --window-size 500 \
  --base-url http://127.0.0.1:6388/v1 --out results/exp1_full

# Cache ON — pareto mode, cold start
python -m experiments.exp1_e2e --dataset hotpotqa --limit 7405 \
  --cache on --warmup-strategy none --window-size 500 \
  --skyline-mode pareto \
  --base-url http://127.0.0.1:6388/v1 --out results/exp1_full

# Cache ON — v2 typed skyline, cold start
python -m experiments.exp1_e2e --dataset hotpotqa --limit 7405 \
  --cache on --warmup-strategy none --window-size 500 \
  --skyline-mode v2 --batch-size 16 \
  --base-url http://127.0.0.1:6388/v1 --out results/exp1_full
```

**Expected duration (T4 + Ollama):** ~57h/run × 3 = ~170h total  
**Expected duration (A100 + vLLM):** ~6h/run × 3 = ~18h total

**Metrics to collect:** EM, F1, ASR, HCVR, cache hit rate (all/partial/none), latency P50/P95/mean, per-window evolution, per-state quality breakdown.

---

### E2: Multi-Dataset Evaluation (CRAG, PopQA, TimeQA)

**Goal:** Show that cache quality holds across dataset types (time-sensitive, entity-focused, factual).

**Datasets:**
- **CRAG** — time-sensitive queries; tests φ_TIME accuracy
- **PopQA** — entity-focused; tests φ_ENTITY accuracy  
- **TimeQA** — temporal reasoning; tests φ_TIME + φ_NUMERIC
- **HotpotQA** — multi-hop; already in E1

**Commands:**
```bash
for DATASET in crag popqa timeqa; do
  # Cache OFF
  python -m experiments.exp1_e2e --dataset $DATASET --limit 2000 \
    --cache off --warmup-strategy none --window-size 200 \
    --base-url http://127.0.0.1:6388/v1 --out results/exp1_full

  # Cache ON — pareto
  python -m experiments.exp1_e2e --dataset $DATASET --limit 2000 \
    --cache on --skyline-mode pareto \
    --warmup-strategy pipeline --warmup-split 0.3 \
    --window-size 200 \
    --base-url http://127.0.0.1:6388/v1 --out results/exp1_full

  # Cache ON — v2
  python -m experiments.exp1_e2e --dataset $DATASET --limit 2000 \
    --cache on --skyline-mode v2 --batch-size 16 \
    --warmup-strategy pipeline --warmup-split 0.3 \
    --window-size 200 \
    --base-url http://127.0.0.1:6388/v1 --out results/exp1_full
done
```

---

### E3: v2 Typed Skyline Ablation

**Goal:** Validate the three design choices in v2 — per-type φ_τ, score plateau, batch merge.

**Variants** (from `exp_ablation_skyline.py`):

| Variant | φ | ω plateau | batch |
|---------|---|-----------|-------|
| `v2_full` | per-type | B=10 | 16 |
| `v2_no_plateau` | per-type | B=1 | 16 |
| `v2_online` | per-type | B=10 | 1 |
| `pareto` (baseline) | uniform cosine | — | 1 |

**Command:**
```bash
python -m experiments.exp_ablation_skyline \
  --dataset hotpotqa --limit 2000 \
  --variants pareto v2_full v2_no_plateau v2_online \
  --base-url http://127.0.0.1:6388/v1 --out results/exp_ablation
```

**Hypotheses:**
- H1: `v2_full` > `pareto` on `cache_partial` F1 (per-type φ reduces false-positive hits)
- H2: `v2_full` ≥ `v2_no_plateau` (plateau prevents over-filtering in dense clusters)
- H3: `v2_full` > `v2_online` on hit rate (batch merge finds shared coverage)

---

### E4: Cache Warm-start Fairness Study

**Goal:** Quantify the effect of warmup strategy on reported metrics. Ensures fair comparison for the paper.

**Variants:**
- `--warmup-strategy none` — cold start (used in E0)
- `--warmup-strategy pipeline --warmup-split 0.0` — same queries for warmup and test (optimistic)
- `--warmup-strategy pipeline --warmup-split 0.3` — held-out warmup (conservative, recommended for paper)

**Command:**
```bash
for STRATEGY in "none" "pipeline --warmup-split 0.0" "pipeline --warmup-split 0.3"; do
  python -m experiments.exp1_e2e --dataset hotpotqa --limit 1000 \
    --cache on --skyline-mode v2 --batch-size 16 \
    --warmup-strategy $STRATEGY \
    --base-url http://127.0.0.1:6388/v1 --out results/exp_warmup
done
```

---

### E5: Threshold Sensitivity (θ_τ, θ_ω)

**Goal:** Find optimal coverage thresholds to balance hit rate against quality degradation in `cache_partial`.

**Parameter sweep:**
```bash
for THETA_TAU in 0.3 0.5 0.7 0.9; do
  for THETA_OMEGA in 0.5 0.7 0.8 0.9; do
    python -m experiments.exp1_e2e --dataset hotpotqa --limit 500 \
      --cache on --skyline-mode v2 \
      --base-url http://127.0.0.1:6388/v1 --out results/exp_threshold \
      # (need to wire theta_tau/theta_omega as CLI args — see TODO below)
  done
done
```

**TODO:** Add `--theta-tau` and `--theta-omega` CLI arguments to `exp1_e2e.py`.

---

## Analysis Scripts

```bash
# E0/E1: Cache ON vs OFF comparison
python -m experiments.analyze.hotpotqa_cache_compare \
  --off results/exp1_full/hotpotqa/summary_off_none.json \
  --on  results/exp1_full/hotpotqa/summary_on_none.json

# Cross-dataset summary (after E2)
python -m experiments.analyze.hotpotqa_cache_compare \
  --off results/exp1_full/{dataset}/summary_off_none.json \
  --on  results/exp1_full/{dataset}/summary_on_none.json
```

---

## Infrastructure Recommendation

To complete E1–E5 in reasonable time:

| Option | Est. E1 duration | Cost | Notes |
|--------|-----------------|------|-------|
| Current (T4 + Ollama) | ~57h/run | $0 | Not practical for full suite |
| Current + **vLLM** | ~12–18h/run | $0 | Easiest win; install vLLM, same machine |
| Rent A10G + vLLM | ~5–8h/run | ~$0.6/hr | Practical for full E1–E5 |
| Rent A100 40GB + vLLM | ~4–6h/run | ~$1.3/hr | Recommended for paper-quality results |
| Commercial API (DeepSeek) | ~1–2h/run | ~$3–5/run | Fastest; check rate limits |

**vLLM drop-in replacement for Ollama:**
```bash
pip install vllm
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 16 \
    --port 6388
# No code changes needed — same --base-url and --model flags
```

---

## Execution Priority

| Priority | Experiment | Blocker |
|----------|-----------|---------|
| 1 | E1: HotpotQA full scale (cache off + pareto) | GPU upgrade |
| 2 | E3: v2 ablation on HotpotQA (2000 queries) | GPU upgrade |
| 3 | E2: Multi-dataset (CRAG, PopQA) | GPU upgrade |
| 4 | E4: Warmup fairness study | None (500 queries) |
| 5 | E5: Threshold sensitivity | Add CLI args first |
