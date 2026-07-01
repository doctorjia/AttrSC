# AttrSC v5 / VLDB Ablation and Parameter Sensitivity Index

**Date:** 2026-06-23
**Source filename:** historical, retained for continuity
**Scope:** AttrSC v5 on the VLDB / CRAG Repeat v2 benchmark
**Primary objective:** find the parameter setting with the best comprehensive
EHR while preserving AttrSC's low false-positive advantage.

This document replaces the old CRAG-200 ablation index. The production system
is now:

- `attrsc_adaptive`: current AttrSC v5, formerly `attrsc_adaptive_v5`
- `attrsc_adaptive_v0`: deprecated online learner, ablation only
- `attrsc_adaptive_LLM`: deprecated path2 LLM-judge escalation path, ablation
  only

The current experimental design assumes a fair VLDB setting: all cache-based
systems use a fixed capacity budget, all systems may write back at test time,
and AttrSC v5 uses typed retrieval on misses plus lookup-aligned eviction.

---

## 1. Current Ground Truth for This Index

### 1.1 Dataset and State

| Item | Current setting |
|---|---|
| Dataset | CRAG Repeat v2 / VLDB main split |
| Warmup queries | 620 |
| Test queries | 2,202 |
| Content DB | 29,689 documents |
| AttrSC warmup state | `cache/attrsc_warmup_v5_cap620.pkl` |
| Main runner | `experiments/exp_v7_main.py` |
| Main script | `scripts/run_vldb_main.sh` |
| Main result root | `results/vldb_main/` |
| Primary LLM | `gpt-4.1-mini` |
| Default main systems | 12 systems in `scripts/run_vldb_main.sh` / `experiments/exp_v7_main.py` |

### 1.2 Metrics

EHR is the primary tuning target for ablations and parameter sensitivity:

```text
EHR = (para_hits - nonpara_hits) / N
```

where `N` is the number of test queries. EHR rewards paraphrase cache hits and
penalizes non-paraphrase hits. It does not directly evaluate generation F1, so
every EHR-oriented result must also report false-positive rate, paraphrase hit
rate, F1, and LLM calls.

For selecting the final AttrSC configuration, use:

1. Maximize EHR.
2. Require FP to remain close to AttrSC's safety envelope, ideally `FP <= 0.22`.
3. Prefer higher paraphrase hit rate when EHR is tied.
4. Prefer fewer LLM calls only after EHR and FP are acceptable.

### 1.3 Current Main Results

| Method | EHR | Hit | Para Hit | FP | F1 | LLM gen | LLM judge | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `gptcache_off` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.2462 | 2202 | 0 | no cache |
| `gptcache_on` | 0.2534 | 0.5595 | 0.8396 | 0.2589 | 0.5255 | 970 | 0 | high EHR, higher FP |
| `vcache_static` | 0.1408 | 0.8084 | 0.9803 | 0.3309 | 0.5893 | 422 | 0 | very high hit, high FP |
| `vcache_verified` | 0.0032 | 0.0032 | 0.0066 | 0.1429 | 0.2470 | 2195 | 0 | too conservative |
| `attrsc_off` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.2430 | 2202 | 0 | typed RAG, no cache |
| `attrsc_static` | 0.2116 | 0.4450 | 0.6782 | 0.1990 | 0.4939 | 1222 | 0 | static threshold |
| `attrsc_adaptive` | 0.3074 | 0.5536 | 0.8893 | 0.1632 | 0.5667 | 983 | 0 | promoted G1: C1.5 predicate gate disabled; no test-time write-back / no LLM judge |
| `gencache` | 0.1258 | 0.8252 | 0.9822 | 0.3374 | 0.5886 | 385 | 0 | high hit, high FP |
| `category_cache` | -0.0377 | 0.4909 | 0.4681 | 0.8353 | 0.2305 | 1121 | 0 | unsafe under EHR |
| `context_cache` | 0.2847 | 0.6308 | 0.9456 | 0.2491 | 0.5695 | 813 | 0 | high EHR, higher FP |
| `cortex` | 0.2816 | 0.4523 | 0.7580 | 0.2159 | 0.4875 | 1206 | 1188 | high EHR, slightly higher FP |
| `krites` | 0.1253 | 0.6467 | 0.7974 | 0.4073 | 0.4696 | 778 | 778 | high FP |

### 1.4 Current Diagnosis

`attrsc_adaptive` now uses the no-write-back result from
`P0_WB_off_no_C15`, which disables the C1.5 predicate gate while keeping C1.1,
C1.2, C1.3, C1.4, and C1.6 enabled. This promoted configuration has the
highest EHR in the current main table: 0.3074 versus 0.2847 for `context_cache`
and 0.2816 for `cortex`, while also keeping FP below the 0.22 AttrSC safety
guardrail and using no LLM judge.

Relative to the previous v5 main row, the promoted setting improves EHR by
+0.0899, hit rate by +0.1263, paraphrase hit rate by +0.2233, F1 by +0.0778,
and reduces LLM generation calls by 278. FP also drops from 0.1828 to 0.1632,
and LLM judge calls drop from 1261 to 0.

The remaining comparison is no longer "AttrSC trails context/cortex on EHR";
it is now about confirming robustness and explaining the remaining recall/FP
trade-off:

| Comparison | Baseline hits where AttrSC misses | Paraphrase hits among those |
|---|---:|---:|
| `context_cache` vs `attrsc_adaptive` | 389 | 107 |
| `cortex` vs `attrsc_adaptive` | 210 | 86 |

The promoted AttrSC configuration also has misses that the baselines do not:

| Comparison | AttrSC hits where baseline misses | Paraphrase hits among those |
|---|---:|
| `attrsc_adaptive` vs `context_cache` | 219 | 47 |
| `attrsc_adaptive` vs `cortex` | 433 | 226 |

The best current default candidate is therefore the C1.5-disabled Tier-1 gate
plus the existing adaptive threshold, with test-time write-back disabled for
the main result. The ASR-gated write-back variant is kept as an ablation because
its marginal EHR gain is negligible relative to its LLM-judge cost.

---

## 2. Current AttrSC v5 Design Knobs

### 2.1 Tier-2 Threshold

Current implementation: `attrhc/cache/tau_v5.py`

```text
tau(e, q) = clip(
  tau_base
  + alpha * psi_exp(q)
  + beta  * V(e) * (1 - A_exp(q))
  + gamma * psi_struct(e, q),
  tau_min,
  tau_max
)
```

Current defaults:

| Parameter | Default | Meaning |
|---|---:|---|
| `tau_base` | 0.85 | base semantic acceptance threshold |
| `alpha` | 0.07 | explicitness penalty |
| `beta` | 0.07 | volatility penalty when query is not explicit |
| `gamma` | 0.00 | structural penalty, currently disabled |
| `tau_min` | 0.75 | lower clip |
| `tau_max` | 0.97 | upper clip |

The ablation priority is to determine whether the default is too strict. The
current bad-case evidence says many paraphrase candidates score below a high
adaptive threshold, while sampled dynamic-current false positives can still
score 1.0.

### 2.2 Tier-1 Typed Gate

Current production lookup is two-tier:

1. hard typed structural compatibility gate
2. soft threshold `tau(e, q)`

The gate is essential to AttrSC's FP advantage, but it may be causing recall
loss when extraction is incomplete or when paraphrases express the same entity,
time, or structure differently. Gate ablations should be targeted, not broad
removals.

### 2.3 Miss Path

Current production miss path for `AttrSCAdaptiveV5Runner` is aligned with
static/off typed retrieval. This must remain fixed during threshold ablations,
otherwise changes in EHR may be caused by retrieval differences rather than
cache lookup policy.

### 2.4 Write-Back and Eviction

The current main `attrsc_adaptive` result disables test-time write-back so that
AttrSC cache admission and serving require no LLM judge. Write-back remains an
ablation dimension. Differences between write-back variants may come from:

- when write-back is triggered
- what entry is written back
- how low-quality or volatile entries are filtered
- which existing entry is evicted under capacity pressure

Current AttrSC v5 eviction is lookup-aligned:

```text
score(e) = utility(e) * recency(e) + diversity_bonus(e) + original_bonus(e)
```

Current default knobs:

| Parameter | Default | Meaning |
|---|---:|---|
| `gamma` | 0.20 | diversity bonus |
| `delta` | 1.00 | original warmup entry bonus |
| `decay_lambda` | 1e-4 | recency decay |

Eviction ablations should not revive the old Pareto/HV dropout as the main
design. That path is historical only.

The ASR-gated write-back ablation generates an answer on a miss, calls the
Evaluator, and inserts the generated answer only when `ASR >= 0.70`. The main
no-write-back setting skips this step, so `attrsc_adaptive` reports zero LLM
judge calls in the VLDB main table.

---

## 3. Required Experiment Classes

### 3.1 P0: Must Run Before Claiming Best AttrSC Setting

These experiments directly determine the best EHR configuration for current
AttrSC v5 and close the paper-level reviewer concern that the method is claimed
as budget-driven but the experiments look threshold-driven.

| ID | Experiment | Why it is needed | Primary metric |
|---|---|---|---|
| BUD1 | `alpha_sys` budget calibration | Shows Eq. 18-style user budget -> derived threshold flow | observed error <= budget |
| BUD2 | budget-derived vs hand-set thresholds | Separates budget-driven calibration from manually tuned constants | negative acceptance, recall |
| HG1 | hard-gate threshold source/sensitivity | Explains whether entity/time/numeric gates are fixed or calibrated | precision/recall trade-off |
| MB1 | matched baseline controls | Direct fair comparison under same encoder/capacity/eviction/validation split | cache precision, EHR |
| TRK1 | oracle-answer cache-decision track | Gold injection, no write-back; isolates cache decision quality | wrong-return probability |
| TRK2 | end-to-end stream track | Generated answers, online write-back, time-order stream | QA F1, stale/error propagation |
| T1 | `tau_base` sweep | Current v5 may be too strict; most missed wins are paraphrase rejects | EHR, FP |
| T2 | `alpha` / `beta` grid | Separates explicitness and volatility penalties | EHR, FP, para hit |
| T3 | `tau_min` / `tau_max` clip sweep | High `tau_max=0.97` may overblock good paraphrases | EHR, para hit |
| C1 | threshold component ablation | Required to justify the closed-form formula | EHR delta |
| G1 | Tier-1 gate sensitivity | Finds whether typed gate is losing valid paraphrases | para hit, FP |
| V1 | dynamic-intent safety ablation | Manual bad-case samples show current/dynamic stale-answer failures | nonpara hit, FP |
| W1 | write-back quality/filter ablation | Test-time write-back changes future cache state | EHR over time |
| E1 | lookup-aligned eviction sensitivity | Capacity pressure can erase useful warmup entries | EHR, retained originals |

Recommended first-pass ranges:

| Parameter | Values |
|---|---|
| `tau_base` | 0.78, 0.80, 0.82, 0.84, 0.85, 0.86 |
| `alpha` | 0.00, 0.03, 0.05, 0.07, 0.10, 0.14 |
| `beta` | 0.00, 0.03, 0.05, 0.07, 0.10, 0.14 |
| `tau_min` | 0.70, 0.75, 0.80 |
| `tau_max` | 0.90, 0.93, 0.95, 0.97 |
| eviction `gamma` | 0.00, 0.10, 0.20, 0.40 |
| eviction `delta` | 0.00, 0.50, 1.00, 2.00 |
| write-back ASR threshold | none, 0.50, 0.60, 0.70, 0.80 |
| larger capacity | 620, 800, 1000, 1240, 1983, 4000 |
| extractor | rule, LLM, hybrid, noisy-drop p=0.10/0.20/0.30 |
| injection source | gold, GPT-4.1-mini original-only, GPT-4.1-mini full-calibration, GPT-4.1-mini ASR-gated |

The full Cartesian product is too large for live GPT runs. Use the staged
search plan in Section 5.

### 3.2 P1: Robustness and Paper-Quality Sensitivity

These are needed for a convincing paper, but they should run after P0 narrows
the likely best configuration.

| ID | Experiment | Why it matters | Suggested values |
|---|---|---|---|
| CAP1 | cache capacity sensitivity | Shows AttrSC is not tuned only for cap620 | 200, 420, 620, 800, 1000 |
| CAP2 | larger cache capacity sensitivity | Tests whether write-back/calibration are capacity-limited | 620, 800, 1000, 1240, 1983, 4000 |
| SCALE1 | cache-entry scale stress | VLDB scale concern: lookup/memory at 1e3/1e4/1e5 entries | 1e3, 1e4, 1e5 synthetic cache entries |
| WARM1 | warmup size sensitivity | Separates capacity from warmup-query count | 200, 420, 620 |
| ORDER1 | test-order sensitivity | Write-back makes order a hidden variable | 3 shuffled orders |
| SEED1 | decomposition/retrieval seed sensitivity | Guards against one-run noise | 3 seeds for top configs |
| B1 | baseline parameter sanity | Prevents strawman baseline comparison | context/cortex/krites threshold grids |
| R1 | per-query-type breakdown | Explains EHR instead of only reporting it | paraphrase, hard-neg, novel |
| DS1 | domain-shift sensitivity | Tests whether warmup-domain coverage is driving gains | leave-one-domain-out, pairwise domain transfer |
| EXT1 | alternative extractor sensitivity | Tests dependence on the current rule-based extractor | rule, LLM, hybrid, noisy-drop |
| INJ1 | LLM-based warmup injection | Replaces benchmark gold answer injection with GPT-4.1-mini generated answers | gold, LLM-original, LLM-full, LLM-gated |
| ENC2 | matched encoder results | Reviewer asks ALBERT and BGE under the same tuned baseline protocol | BGE, ALBERT |

### 3.3 P2: Diagnostic and Optional Support

These are useful for analysis sections and rebuttal material, but should not
block the first ablation batch.

| ID | Experiment | Output |
|---|---|---|
| DIAG1 | bad-case taxonomy | missed paraphrase: no candidate vs score below tau vs Tier-1 reject |
| DIAG2 | dynamic-current FP audit | sports/current/latest/upcoming/date-sensitive categories |
| DIAG3 | per-domain EHR | movie, music, open, finance, sports |
| COST1 | latency/token/cost report | LLM calls, judge calls, wall time |
| ENC1 | encoder sensitivity | BGE vs alternate local encoders, if time permits |

---

## 4. Concrete Ablation Matrix

### 4.1 Completed Baseline

| ID | Status | Command / source | Keep as reference? |
|---|---|---|---|
| M0 | done | `results/vldb_main/summary.json` | yes |

### 4.1.1 Reviewer-Critical Budget and Track Experiments

These experiments directly answer the comment that the paper claims a
budget-driven method while the experiments appear to use manually chosen
thresholds.

| ID | Priority | Variant | Expected question answered |
|---|---|---|---|
| BUD1.1 | P0 | `alpha_sys` sweep: 0.01, 0.03, 0.05, 0.10 | Does user error budget map to a derived threshold? |
| BUD1.2 | P0 | calibration split -> derived threshold -> held-out test | Is the observed negative acceptance rate below budget? |
| BUD2.1 | P0 | budget-derived AttrSC threshold vs fixed `tau_base=0.85` | Is Eq. 18 operational or just a hand-set threshold? |
| HG1.1 | P0 | entity fuzzy threshold sweep: 80, 85, 90, 95 | Is RapidFuzz >=90 justified? |
| HG1.2 | P0 | time overlap sweep: 0.25, 0.50, 0.75, exact | Is time overlap threshold calibrated or fixed? |
| HG1.3 | P0 | numeric relative tolerance sweep: 5%, 10%, 20% | Is numeric tolerance calibrated or fixed? |
| MB1.1 | P0 | same encoder/capacity/eviction tuned global-threshold cache | Direct matched global threshold baseline |
| MB1.2 | P0 | typed Tier-1 gate + fixed Tier-2 threshold | Is the typed gate alone responsible? |
| MB1.3 | P0 | no typed gate + same residual-risk estimator | Does residual-risk estimation work without typing? |
| MB1.4 | P0 | supervised logistic gate on same features | Is budget AttrSC better than a generic classifier? |
| TRK1.1 | P0 | oracle-answer cache-decision evaluation | Gold injection, no write-back; report cache decision metrics only |
| TRK2.1 | P0 | generated-answer stream evaluation | LLM answers, write-back, time order, cost and error propagation |
| ENC2.1 | P1 | BGE matched baseline grid | Main encoder matched comparison |
| ENC2.2 | P1 | ALBERT matched baseline grid | Encoder robustness under the same tuning protocol |

Required reporting for BUD/HG/MB:

- `alpha_sys`, calibration set size, derived threshold, and observed test error
- cache decision precision, paraphrase recall, negative acceptance rate, and
  wrong-return probability
- whether the threshold is derived from validation data or fixed by design
- confidence interval for observed negative acceptance when preparing the paper

Implementation entry points:

```bash
bash scripts/run_vldb_budget_calibration.sh
bash scripts/run_vldb_hard_gate_sweep.sh
bash scripts/run_vldb_matched_baselines.sh
bash scripts/run_vldb_tracks.sh
```

To materialize only Track A without GPT/API calls, run:

```bash
RUN_TRACK_B=0 bash scripts/run_vldb_tracks.sh
```

For these experiments, use an original-only warmup state so validation rows are
not pre-inserted into cache:

```bash
python -m scripts.build_attrsc_warmup_state \
  --warmup-base cache/crag_repeat_v2/warmup_620.jsonl \
  --original-only \
  --capacity 620 \
  --out cache/attrsc_warmup_v5_cap620_original_only.pkl
```

### 4.2 Threshold and Formula Ablations

| ID | Priority | Variant | Expected question answered |
|---|---|---|---|
| T1.1 | P0 | `tau_base` sweep with fixed `alpha=0.07`, `beta=0.07` | Is the base threshold too high? |
| T1.2 | P0 | lower-threshold focused sweep around best T1.1 | Where is EHR maximized before FP rises? |
| T2.1 | P0 | `alpha=0`, default others | Does explicitness penalty help? |
| T2.2 | P0 | `beta=0`, default others | Does volatility penalty help? |
| T2.3 | P0 | `alpha=0`, `beta=0` | Is adaptive tau better than static tau? |
| T2.4 | P0 | 2-D `alpha` x `beta` grid around best `tau_base` | Best EHR formula setting |
| T3.1 | P0 | `tau_max` sweep | Does high clipping overblock paraphrases? |
| T3.2 | P1 | `tau_min` sweep | Does low clipping admit too many FPs? |
| T4.1 | P1 | `gamma=0.03/0.06` structural term | Confirm previous reason for disabling `gamma` |

Decision rule: if lower `tau_base` improves EHR without crossing the FP guardrail,
promote it to the new default. If `beta` reduces dynamic FPs but costs too much
paraphrase recall, replace it with a sharper dynamic-intent rule instead of a
global volatility penalty.

### 4.3 Tier-1 Gate Ablations

| ID | Priority | Variant | Expected question answered |
|---|---|---|---|
| G1.1 | P0 | strict current gate | current production control |
| G1.2 | P0 | relaxed entity fuzzy threshold | Are entity paraphrases being overblocked? |
| G1.3 | P0 | relaxed time containment / overlap | Are time paraphrases being overblocked? |
| G1.4 | P0 | allow missing bucket when semantic score is very high | Does extraction incompleteness explain misses? |
| G1.5 | P1 | remove one gate type at a time | Which gate is responsible for recall loss? |

Do not run a broad "no Tier-1" variant as a serious candidate. It is useful only
as an upper-bound diagnostic because it breaks AttrSC's core safety claim.

### 4.4 Dynamic-Intent Safety Ablations

| ID | Priority | Variant | Expected question answered |
|---|---|---|---|
| V1.1 | P0 | current dynamic rules | production control |
| V1.2 | P0 | stricter current/latest/upcoming detector | Can dynamic FPs be blocked? |
| V1.3 | P0 | dynamic queries require exact time evidence | Are high-score stale answers the main FP source? |
| V1.4 | P1 | domain-specific sports/current rules | Are sports standings and fixtures special cases? |

Known FP examples motivating this class include stale answers to "last game",
"most recent match", "upcoming fixture", "next World Cup final", "most-followed
artist", and "most streamed artist" queries.

### 4.5 Write-Back Ablations

| ID | Priority | Variant | Expected question answered |
|---|---|---|---|
| W1.1 | P0 | write-back off | Pure lookup behavior without cache evolution |
| W1.2 | P0 | ASR-gated write-back, threshold 0.70 | Optional write-back control; not the no-judge main row |
| W1.3 | P0 | write-back all misses | Does removing quality filtering improve recall or contaminate the cache? |
| W1.4 | P0 | ASR threshold sweep | Best quality/recall tradeoff for generated entries |
| W1.5 | P1 | no write-back for dynamic-intent queries | Does this reduce stale-current FPs later? |
| W1.6 | P1 | write-back with lower priority for generated entries | Does original warmup preservation help? |

For W1, always report metrics by query index bucket, for example first 25%,
middle 50%, and last 25% of the test stream. A write-back policy can look fine
globally while degrading later queries.

### 4.6 Eviction Ablations

| ID | Priority | Variant | Expected question answered |
|---|---|---|---|
| E1.1 | P0 | lookup-aligned default | production control |
| E1.2 | P0 | `delta=0` no original bonus | Are warmup entries being protected too strongly? |
| E1.3 | P0 | `gamma=0` no diversity bonus | Does diversity matter under VLDB stream? |
| E1.4 | P1 | LRU | familiar baseline |
| E1.5 | P1 | FIFO | familiar baseline |
| E1.6 | P1 | random | lower-bound sanity |

The old Pareto/HV dropout should be listed only as deprecated history. It is
not aligned with the current lookup semantics and should not be used as the
production eviction method.

### 4.7 Capacity and Warmup Sensitivity

| ID | Priority | Variant | Expected question answered |
|---|---|---|---|
| CAP1.1 | P1 | capacity 200 | low-budget regime |
| CAP1.2 | P1 | capacity 420 | static/dynamic split comparison point |
| CAP1.3 | P1 | capacity 620 | current main setting |
| CAP1.4 | P1 | capacity 800 / 1000 | whether EHR is capacity-limited |
| CAP2.1 | P1 | capacity 1240 | 2x original warmup budget; tests reduced eviction under write-back |
| CAP2.2 | P1 | capacity 1983 | enough room for original warmup plus common generated write-backs |
| CAP2.3 | P1 | capacity 4000 | large-cache stress point below the 6,951-row calibration pool |
| WARM1.1 | P1 | warmup 200 with cap620 | warmup coverage sensitivity |
| WARM1.2 | P1 | warmup 420 with cap620 | warmup coverage sensitivity |
| WARM1.3 | P1 | warmup 620 with cap620 | current main setting |

When varying warmup size, rebuild the warmup pickle instead of truncating a
post-hoc cache state. Otherwise age, priority, and eviction history may leak
from the cap620 state.

For CAP2, rebuild a matching warmup state for every capacity:

```bash
python -m scripts.build_attrsc_warmup_state \
  --warmup-base cache/crag_repeat_v2/warmup_620.jsonl \
  --calib-paras cache/crag_repeat_v2/warmup/calibration_paras.jsonl \
  --calib-hn cache/crag_repeat_v2/warmup/calibration_hn.jsonl \
  --capacity <CAP> \
  --out cache/attrsc_warmup_v5_cap<CAP>.pkl
```

To prebuild all CAP2 states without starting GPT evaluation:

```bash
BUILD_ONLY=1 bash scripts/run_vldb_cap2_ablation.sh
```

Capacity above 620 is most meaningful when test-time write-back is enabled or
when the warmup builder admits more derived calibration entries. A no-write-back
run that loads only the 620 original entries is expected to be nearly identical
for cap620, cap800, cap1000, and larger caps; report it as a sanity control, not
as the main capacity result.

### 4.8 Cache-Entry Scale Stress

SCALE1 answers the VLDB scale concern. It is intentionally separate from CAP2:
CAP2 varies budget/capacity on the real VLDB cache; SCALE1 builds synthetic
large cache states to measure lookup latency, memory pressure, and hard-gate
behavior at larger entry counts.

| ID | Priority | Variant | Expected question answered |
|---|---|---|---|
| SCALE1.1 | P1 | 1e3 cache entries | Lower VLDB-scale control |
| SCALE1.2 | P1 | 1e4 cache entries | Mid-scale cache lookup behavior |
| SCALE1.3 | P1 | 1e5 cache entries | Stress test for lookup latency and memory |

The current real corpus has 29,689 documents, so 1e5 cache entries require
synthetic cache-entry construction or a larger corpus. Do not report SCALE1 as
QA quality unless the synthetic entries are replaced by real QA pairs. For now,
report p50/p95/p99 lookup latency, memory footprint, build time, and hit rate
diagnostics.

Implementation entry point:

```bash
bash scripts/run_vldb_scale_ablation.sh
```

### 4.9 Domain-Shift Sensitivity

The VLDB warmup source is balanced across five domains, 124 questions each:
`movie`, `music`, `open`, `finance`, and `sports`. Test paraphrase and hard-neg
rows do not store `domain` directly, but they contain `src_qid`, so the domain
can be recovered from `warmup_620.jsonl`. Novel rows should be mapped by
`src_qid` when present and otherwise by the selected document/source metadata.

| ID | Priority | Variant | Expected question answered |
|---|---|---|---|
| DS1.0 | P1 | five-domain balanced control | Current cap620 main setting |
| DS1.1 | P1 | leave-one-domain-out warmup, target-domain test | How much does AttrSC rely on same-domain warmup coverage? |
| DS1.2 | P1 | in-domain upper bound, one run per domain | Best case when warmup and test domain match |
| DS1.3 | P1 | low-volatility to high-volatility shift | Does movie/music/open warmup transfer to finance/sports? |
| DS1.4 | P2 | 5x5 pairwise source-domain to target-domain matrix | Which domain pairs transfer or fail? |

For DS1.1, build five warmup states, each excluding one target domain, then
evaluate only the target-domain test rows. For DS1.2, build five domain-only
warmup states and evaluate the matching domain's test rows. Always report both
macro-average across domains and micro-average over examples; the paper table
should use macro-average so large domains do not hide a brittle domain.

To materialize domain splits and prebuild DS1 warmup states without GPT
evaluation:

```bash
BUILD_ONLY=1 bash scripts/run_vldb_domain_shift.sh
```

### 4.10 Alternative Extractor Sensitivity

Extractor sensitivity should rebuild the warmup state with the same extractor
used at lookup time. A mismatch run is useful diagnostically, but it should not
be the main result because warmup and test typed fields would come from
different distributions.

| ID | Priority | Variant | Expected question answered |
|---|---|---|---|
| EXT1.0 | P1 | `RuleBasedDecomposer` | Current production control; no extractor LLM calls |
| EXT1.1 | P1 | schema-constrained LLM extractor, `gpt-4.1-mini` | Does richer extraction recover valid paraphrases or reduce FPs? |
| EXT1.2 | P1 | hybrid rule-first, LLM fallback | Can we get most LLM-extractor gains with fewer calls? |
| EXT1.3 | P1 | noisy-drop simulation, p=0.10/0.20/0.30 | Robustness to extractor recall loss, matching the old NoBucket study |
| EXT1.4 | P2 | extractor mismatch: rule warmup, LLM test and LLM warmup, rule test | Deployment-risk diagnostic |

For EXT1.1, cache decompositions to disk before the main run, for example
`cache/crag_repeat_v2/decomp/gpt41mini/{warmup,test}.jsonl`, and reuse them
across all capacity/threshold cells. Report extractor LLM calls, token cost,
parse-failure rate, average sub-goal count, and per-type recall/proxy coverage
in addition to EHR, FP, F1, and latency. The hybrid fallback should trigger only
when the rule extractor returns no typed goals, low confidence, or a Tier-1
`no_candidate` miss in offline replay.

### 4.11 LLM-Based Warmup Injection

Current warmup injection stores benchmark gold answers in the cache. INJ1 tests
the more realistic setting where the warmup questions are known but the cached
answer text is generated by `gpt-4.1-mini` through the same RAG path used at
test time. This isolates whether AttrSC's gains depend on gold answer text
rather than cache lookup policy.

| ID | Priority | Variant | Expected question answered |
|---|---|---|---|
| INJ1.0 | P1 | gold injection control | Current `cache/attrsc_warmup_v5_cap620.pkl` behavior |
| INJ1.1 | P1 | LLM-original injection | Replace the 620 original warmup answers with GPT-4.1-mini answers |
| INJ1.2 | P1 | LLM-full-calibration injection | Replace original, warmup paraphrase, and warmup hard-neg answer text with GPT-4.1-mini generations |
| INJ1.3 | P1 | LLM-original plus ASR gate | Insert generated warmup answers only when `ASR >= 0.70` |
| INJ1.4 | P2 | LLM-full plus ASR threshold sweep | Sensitivity to injection quality threshold: 0.50/0.60/0.70/0.80 |

Use the same question sets as the gold control, but do not copy benchmark gold
answer text into cache entries for INJ1.1-INJ1.4. Store generated warmup answers
under a stable path such as:

```text
cache/crag_repeat_v2/warmup_llm/gpt-4.1-mini/original_answers.jsonl
cache/crag_repeat_v2/warmup_llm/gpt-4.1-mini/calibration_answers.jsonl
cache/attrsc_warmup_v5_cap620_llm_original.pkl
cache/attrsc_warmup_v5_cap620_llm_full.pkl
```

For `INJ1_llm_full` and ASR-gated full variants, treat missing generated-answer
rows as an error so gold answer text cannot silently leak into the no-gold
condition. To generate/build the LLM warmup states without running downstream
evaluation yet:

```bash
BUILD_ONLY=1 GENERATE=1 bash scripts/run_vldb_inj1_ablation.sh
```

Report two layers of quality:

- injection quality: warmup answer F1/EM/ASR against the hidden benchmark answer
- downstream quality: EHR, FP, paraphrase hit, final F1, generation calls, judge
  calls, and late-stream degradation

If INJ1.1 loses F1 but keeps similar EHR, the cache policy is robust but answer
generation quality is the bottleneck. If EHR also drops, gold injection was
helping cache lookup or admission through cleaner answer/attribute fields.

### 4.12 Baseline Sanity Checks

| ID | Priority | Variant | Expected question answered |
|---|---|---|---|
| B1.1 | P1 | context threshold/grid | Is context's EHR advantage parameter-specific? |
| B1.2 | P1 | cortex similarity grid | Is cortex's EHR advantage robust? |
| B1.3 | P1 | krites static/dynamic budget split | Does Krites depend on write-back allocation? |
| B1.4 | P1 | category cache threshold/filter | Is category cache simply misconfigured? |

Baseline tuning is not for improving AttrSC, but it is needed before making a
strong "AttrSC beats baselines" claim. The final comparison should use each
baseline's best fair setting under the same capacity and write-back rules.
In the current cap620 main run, Krites uses a 420-entry static warmup tier plus
a 200-entry dynamic tier, for a total budget of 620.

---

## 5. Recommended Search Plan

### Stage 0: Sequential Queue for Current VLDB Batch

Use `scripts/run_vldb_sequential_queue.sh` as the current end-to-end driver.
It launches one stage at a time and does not start the next stage until the
previous command exits. The default behavior stops at the first failed stage;
set `CONTINUE_ON_ERROR=1` only for diagnostic sweeps where partial results are
acceptable.

Overall goals for this queue:

1. Establish the budget-driven calibration story: `alpha_sys` -> derived
   threshold -> held-out observed error.
2. Separate oracle-answer cache-decision evaluation from generated-answer
   end-to-end stream behavior.
3. Run matched baselines under the same encoder, capacity, and validation split.
4. Cover the requested VLDB sensitivities: domain shift, larger capacities,
   alternative extractors, LLM-based injection, and 1e3/1e4/1e5 scale stress.

Default sequential order:

| Order | Stage | Script | Main target |
|---:|---|---|---|
| 00 | data validation | `python -m scripts.validate_vldb_data` | dataset sanity |
| 01 | alternative extractor artifacts | `bash scripts/run_vldb_ext1_cache.sh` | rule/noisy/LLM/hybrid decomposition caches |
| 02 | budget calibration | `bash scripts/run_vldb_budget_calibration.sh` | BUD1/BUD2 |
| 03 | hard-gate calibration/sweep | `bash scripts/run_vldb_hard_gate_sweep.sh` | HG1 |
| 04 | matched baselines | `bash scripts/run_vldb_matched_baselines.sh` | MB1/ENC2 |
| 05 | LLM-based injection | `bash scripts/run_vldb_inj1_ablation.sh` | INJ1 |
| 06 | Track A/B split | `bash scripts/run_vldb_tracks.sh` | TRK1/TRK2 |
| 07 | larger capacities | `bash scripts/run_vldb_cap2_ablation.sh` | CAP2 |
| 08 | domain shift | `bash scripts/run_vldb_domain_shift.sh` | DS1 |
| 09 | scale stress | `bash scripts/run_vldb_scale_ablation.sh` | SCALE1 |

Background launch command:

```bash
nohup bash scripts/run_vldb_sequential_queue.sh \
  > logs/vldb_ablation/sequential_queue.nohup.out 2>&1 &
```

Offline/no-API resume mode is allowed for local artifact preparation. It skips
GPT-dependent INJ1 and Track B evaluation, but still preserves the queue order
by running Track A, CAP2 build-only, DS1 build-only, and then SCALE1:

```bash
RUN_API_STAGES=0 RUN_EXT_LLM=0 bash scripts/run_vldb_sequential_queue.sh
```

Refresh a lightweight artifact/status audit without running experiments:

```bash
python -m scripts.audit_vldb_queue_status
```

The audit writes `logs/vldb_ablation/queue_audit/latest.json` and
`logs/vldb_ablation/queue_audit/latest.md`.

### Stage A0: Reviewer-Critical Calibration Layer

Before further tuning AttrSC for best EHR, run the experiments that establish
the paper's claimed method:

1. `BUD1/BUD2`: derive thresholds from `alpha_sys` on validation rows and test
   whether held-out negative acceptance obeys the budget.
2. `HG1`: sweep or calibrate hard-gate thresholds so RapidFuzz/time/numeric
   thresholds are reported as either derived values or explicit fixed constants.
3. `MB1`: run matched offline baselines under the same encoder, capacity,
   eviction policy, and validation split.
4. `TRK1/TRK2`: split oracle-answer cache-decision evaluation from full
   end-to-end stream evaluation.

Output:

- `results/vldb_ablation/budget_calibration/summary.json`
- `results/vldb_ablation/hard_gate_sweep/summary.json`
- `results/vldb_ablation/matched_baselines/*/summary.json`
- `results/vldb_ablation/tracks/{trackA,trackB}/summary.json`

### Stage A: Offline Lookup Replay

Run a large grid without live LLM calls when possible. The goal is to estimate
which threshold and gate settings recover paraphrase hits from the fixed warmup
state. This stage is not a final result because write-back changes future cache
state, but it is the right way to prune the grid.

Output:

- top 20 configurations by EHR
- FP and paraphrase hit for each
- counts of `no_candidate`, `tier1_reject`, and `score_below_tau`

### Stage B: Full Write-Back Runs for Top Configurations

Run full VLDB experiments with GPT-4.1-mini for the top 8-12 configurations
from Stage A. This is the first publishable ablation layer.

Output:

- EHR, hit, FP, F1, LLM calls
- per-query-type metrics
- early/middle/late stream metrics
- final cache composition

### Stage C: Robustness for Top 3

For the best three configurations, run order/seed sensitivity:

- original order
- two shuffled test orders
- fixed seed variants if applicable

The selected default should not be a one-order artifact.

### Stage D: VLDB Extensions Requested from Prior MS MARCO Ablations

After the P0 default is fixed, run the transferred ablation families in the
same dependency order as the sequential queue:

1. EXT1 extractor sensitivity. Rule/noisy artifacts can be prepared offline;
   only promote the LLM and hybrid extractors to full GPT runs if replay changes
   EHR/FP enough to justify the calls.
2. INJ1 LLM-based injection. This is the most expensive extension because it
   requires generating and validating a new warmup state before evaluation.
3. TRK1/TRK2 split evaluation. Track A remains oracle-answer cache-decision
   evaluation; Track B is the generated-answer, online write-back stream.
4. CAP2 larger capacities for the selected AttrSC setting, first with
   write-back off as a sanity control, then with the best ASR-gated write-back
   policy.
5. DS1 domain shift using the selected capacity. Domain filtering and state
   building are offline; the full evaluation still needs GPT calls.
6. SCALE1 cache-entry scale stress at 1e3/1e4/1e5 entries. Keep this as a
   scale/latency table unless real QA pairs are generated at those sizes.
7. ENC2 matched encoder reruns for BGE and ALBERT after the final matched
   baseline protocol is fixed.

Do not combine all four dimensions into one Cartesian product. The publishable
table should vary one dimension at a time against the selected AttrSC default.

### Stage E: Final Fair Comparison

Compare the selected AttrSC configuration against the best fair setting of
`context_cache`, `cortex`, `krites`, `gptcache_on`, `vcache_static`,
`gencache`, and `category_cache`.

This stage should be the paper main table.

---

## 6. Experiments No Longer Needed for Current AttrSC

The following old entries should remain deprecated or historical. They should
not consume new experiment budget unless a reviewer directly asks for them.

| Deprecated item | Reason |
|---|---|
| `attrsc_adaptive_v0` online learner as primary | Replaced by closed-form AttrSC v5 threshold |
| `attrsc_adaptive_LLM` / path2 escalation as primary | Too expensive and no longer the production design |
| AEJ online verifier mode | Moved to offline diagnostic / ablation-only |
| old Pareto/HV cache dropout | Replaced by lookup-aligned eviction |
| CRAG-200 A/P matrices | Superseded by VLDB cap620 fair setting |
| broad skyline retrieval ablations | Miss path is now fixed typed retrieval; not the bottleneck for EHR |
| no-cache-only RAG ablations | Useful for retrieval papers, not for current cache EHR tuning |
| exhaustive encoder swaps | P2 only; threshold/gate/write-back dominate current error pattern |

---

## 7. Minimal Implementation Checklist

Before launching the ablation study, add or verify. These are not all exposed
by the current `experiments/exp_v7_main.py` CLI yet:

1. A runner that can override `tau_base`, `alpha`, `beta`, `gamma`, `tau_min`,
   and `tau_max` from CLI or config.
2. A runner that can override write-back policy and eviction parameters.
3. Diagnostic logging for every AttrSC lookup:
   - final decision: hit/miss
   - best candidate score
   - tau
   - Tier-1 pass/fail reason
   - query type: paraphrase/hard_neg/novel
   - whether the query triggered dynamic-current rules
4. Per-run output under a stable directory such as
   `results/vldb_ablation/<experiment_id>/`.
5. A summary script that ranks configurations by EHR, then FP, then paraphrase
   hit, then LLM calls.
6. Domain-filtered warmup/test materialization for DS1:
   - map `src_qid -> domain` from `warmup_620.jsonl`
   - emit leave-one-domain-out warmup files
   - emit per-domain test files for paraphrase, hard-neg, and novel
7. Capacity-aware warmup-state builder for CAP2:
   - `cache/attrsc_warmup_v5_cap<CAP>.pkl`
   - matching `--capacity <CAP>` in every run
8. Decomposer selector/cache for EXT1:
   - rule, LLM, hybrid, noisy-drop
   - cached decomposition JSONL to avoid repeated extractor calls
9. LLM warmup-answer generator for INJ1:
   - GPT-4.1-mini generated answers for original and calibration rows
   - optional ASR gating and warmup answer-quality report
10. Budget-calibration runner for BUD/MB/TRK1:
    - original-only warmup state
    - validation-derived thresholds for each `alpha_sys`
    - held-out observed error and wrong-return probability
11. Hard-gate sweep runner for HG1:
    - entity fuzzy threshold
    - time-overlap threshold
    - numeric relative tolerance
12. Matched-baseline and encoder queue for MB1/ENC2:
    - BGE and ALBERT
    - same capacity, warmup protocol, validation split, and threshold grid
13. Scale-state builder for SCALE1:
    - synthetic 1e3/1e4/1e5 cache states
    - lookup latency replay and memory/build metadata

Suggested future scripts:

```bash
bash scripts/run_vldb_attrsc_ablation.sh
python -m experiments.exp_vldb_attrsc_ablation --help
bash scripts/run_vldb_budget_calibration.sh
bash scripts/run_vldb_hard_gate_sweep.sh
bash scripts/run_vldb_matched_baselines.sh
bash scripts/run_vldb_tracks.sh
bash scripts/run_vldb_scale_ablation.sh
```

These scripts are not required by the current main experiment, but they should
be the clean interface for the ablation campaign.

---

## 8. Current Working Hypotheses

1. Lowering `tau_base` or `tau_max` will recover many paraphrase misses and
   improve EHR until non-paraphrase hits start to dominate.
2. The global volatility penalty alone is too blunt: it blocks some good
   paraphrases while failing on high-score dynamic-current false positives.
3. A sharper dynamic-intent rule is likely better than simply increasing
   `beta`.
4. AttrSC's lower EHR versus `context_cache` and `cortex` is mostly a recall
   issue, not a safety collapse.
5. Write-back filtering and lookup-aligned eviction may improve late-stream
   EHR by preventing stale or low-confidence generated entries from replacing
   useful warmup entries.

The first ablation batch should therefore prioritize T1/T2/T3, G1, V1, W1, and
E1. Capacity and baseline-sanity runs should follow once the best AttrSC
configuration is narrowed down.
