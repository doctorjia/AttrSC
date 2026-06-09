# Future Directions for AttrHC — Optimization Roadmap (post-A+B+2D)

> **Status:** Brainstorm, not a plan. The aim is to triage the optimization space
> after [Attempt 5 (selective LLM escalation)](2026-06-08-v6v2-main-eval-results.md#attempt-5--selective-llm-escalation-path-1-negative-result--kept-in-source-as-a-design-lesson)
> closed one obvious cheap path with a clean negative result.
>
> **Reading order:** §1 re-establishes what the current data says about where
> the EHR gap is. §2-§5 are the optimization directions, ranked by *evidence*
> (how well the data supports the hypothesis) × *cost* (how much implementation).

**Date:** 2026-06-09
**Current EHR (attrhc_adaptive, A+B+2D):** 0.1237
**Target:** attrhc_static (0.147) → cortex (0.253) → novel (TBD)
**Constraint:** keep zero-LLM / sub-200-LLM-call cost if possible

---

## 1. Where the EHR gap actually lives (re-read the data)

Before proposing fixes, re-anchor on **where the loss is** with one empirical question: *of the 49 v7 high_cos_hn + 13 v6v2 hard_neg false positives, what do they look like?*

```
49 v7 high_cos_hn FPs — hit_score distribution:
  min=0.9300  median=0.9450  max=0.9970
  → ALL are at the HIGH end of cosine (above the 0.93 clip ceiling).

13 v6v2 hard_neg FPs:
  min=0.9300  median=0.9367  max=1.0000
  → Same pattern.

Sample v7 FPs (from results/v6_v2_main/attrhc_adaptive_per_query.jsonl):
  Q: "what was the date of the last dividend payout for gold?"
     hit_score=0.9377   (warmup is "dividend payout for X")
  Q: "what was the closing price of atxg on monday?"
     hit_score=0.9358   (warmup is "closing price of X on Y")
  Q: "what's the current stock price of guardforce ai co. limited preferred stock?"
     hit_score=0.9348   (warmup is "current stock price of X")
  Q: "what was the closing market price of dbx on last monday?"
     hit_score=0.9663   (warmup is "closing market price of X on Y")
  Q: "can you tell me the opening stock price of impinj for yesterday?"
     hit_score=0.9638   (warmup is "opening stock price of X for Y")
```

**Key finding:** **the 62 hn false positives are NOT in the (cos, φ_attr) borderline zone**. They are at `cos ≥ 0.93` and they share the *structure* of a warmup entry but differ in the *entity* (stock ticker, company name, "yesterday" vs "monday"). AEJ's `entity_weight` and `keyword_weight` both see overlapping surface tokens, so the AEJ score is high.

**Implication for selective LLM escalation (Attempt 5 retrospective):** Path 1's borderline definition `(cos ∈ [0.85, 0.95] ∧ φ_attr ∈ [0.3, 0.6])` was based on the *intuition* that AEJ is uncertain in that zone. The data says the opposite: AEJ is *most wrong* in the high-cos + high-φ zone where the cached answer is the wrong entity / wrong time. LLM escalation in that zone would need to disambiguate entity/time, which is what the LLM is good at — but that's a **Path 2** design (LLM on the high-cos + high-φ risk zone, NOT the borderline).

**What this rules out (more precisely than Attempt 5 did):**
- Selective LLM on AEJ-feature-defined borderline: **ruled out** (AEJ and LLM agree because both are looking at the same features)
- Anything that "softens" the population threshold in the 0.85-0.95 range: **ruled out** (the FPs are at cos ≥ 0.93, not in that range)

---

## 2. Optimization directions (ranked)

Each direction below is labeled with:
- **E**vidence (1-3): 3 = strong data support, 1 = speculative
- **C**ost (1-3): 1 = < 1 day, 2 = 1-3 days, 3 = > 3 days
- **EHR upside:** rough order-of-magnitude from the data

### 2.1 [E=3, C=1, EHR upside: 0.02-0.05] **Path 2 — LLM escalation on high-cos risk zone**

**Hypothesis:** the 62 hn FPs share structure with warmup entries but differ in entity/time. An LLM call can disambiguate this in <300ms (entity substitution is what LLMs are good at). Cortex already does this for ALL HITs and gets EHR 0.253; we can do it for just the ~150 high-cos HITs and likely capture most of the gain at ~half the LLM cost.

**Concrete:**
- New `Borderline = (cos ≥ 0.93) AND (entry has entity-bearing tokens that disagree with query)` — *not* the same as Attempt 5
- Or simpler: **escalate on every HIT with cos ≥ 0.93 in `attrhc_adaptive` mode** — same shape as cortex but reusing AEJ as a pre-filter to skip the obvious paraphrases (cos < 0.93)
- Expected LLM calls: ~150 (vs cortex's 291); expected EHR: 0.18-0.22 (interpolation between adaptive 0.1237 and cortex 0.253)

**Evidence in the data:** the 49 v7 FPs all have hit_score ≥ 0.93, suggesting a `cos ≥ 0.93 → escalate` rule captures nearly all the FPs the LLM could fix. The 13 v6v2 FPs follow the same pattern.

**Cost:** reuse `SelectiveLLMVerifier` from Attempt 5; just change the borderline definition. ~2 hours to wire + smoke + run.

**Risk:** the LLM may agree with AEJ even on entity swaps (LLMs are also sometimes fooled by structural similarity). Need to measure on a held-out set first.

---

### 2.2 [E=3, C=2, EHR upside: 0.01-0.03] **MISS-path selective escalation (counterfactual becomes real)**

**Hypothesis:** the current AEJ feedback loop on the MISS path (line 1254 of `exp_msmarco_balanced.py`) is **counterfactual only** — the LLM verdict doesn't change the served answer. But for **borderline** MISSes (where `t2.phi` is between 0.3 and 0.5, meaning the per-entry model was unsure), a single LLM call *could* update the learner's `correct` label, which would compound over the test set.

**Concrete:**
- On the MISS path, if `t2.entry is not None and 0.3 < t2.phi < 0.5` (per-entry model uncertain), call the LLM to get a "would this HIT have been correct?" verdict
- Use the LLM's verdict (not AEJ's) to update `learner.update(entry, features, llm_correct)`
- Expected: ~50-80 LLM calls in the test set, but the *per-entry thresholds* adapt to the LLM signal, which may improve **future** test queries

**Evidence:** the MISS path already has `features=t2.features` (after Attempt 5's fix). The mechanism is identical to the HIT path; the difference is whether the verdict gates the served answer (HIT) or just the learner's threshold (MISS).

**Cost:** ~4 hours. 50% code reuse from Attempt 5, plus a learner update path.

**Risk:** the learner is already updating on AEJ verdicts in the test phase; adding LLM verdicts on the borderline adds noise to a stable signal. May not help and may even hurt.

---

### 2.3 [E=2, C=3, EHR upside: 0.02-0.05] **Per-entry uncertainty as the new borderline**

**Hypothesis:** the AEJ's `(cos, φ_attr, φ_pres)` features are not the only source of uncertainty. The per-entry learner's `n_observations` and the *width* of the logistic's CI are also uncertainty signals. Borderline queries should be those with **low per-entry data**, not necessarily low `cos`.

**Concrete:**
- Add a per-entry confidence score: `confidence = min(1, n_obs / N_target)` where N_target ≈ 14 (the current fit threshold)
- Borderline = `cos ≥ 0.85 AND confidence < 0.5` (or similar)
- This is the **opposite** of Attempt 5: high-cos queries where the per-entry model hasn't been trained yet are exactly where AEJ can't help

**Evidence:** 86.5% of warmup entries don't have a per-entry fit; these are the ones using the population threshold. A query against an entry with `n_obs = 1` is genuinely uncertain even if `cos = 0.97`.

**Cost:** ~1 day. Need to:
1. Expose per-entry `n_obs` from `PerEntryOnlineLearner` (it has `.n_observations()` already)
2. Add `entry_confidence` to `T2Result.features` or a new field
3. Add SelectiveLLMVerifier variant that uses entry_confidence as borderline

**Risk:** speculative; the population threshold was set precisely so that *no* per-entry fit is needed for the common case. Per-entry uncertainty may not be the binding constraint.

---

### 2.4 [E=3, C=2, EHR upside: 0.01-0.02] **Lower the population threshold clip ceiling (Attempt 3 B's stronger form)**

**Hypothesis:** the 62 hn FPs all have hit_score ≥ 0.93. The current population threshold is `τ_pop = 0.93`. If we lower the clip to `0.95 → 0.91`, we reject MORE high-cos hn queries — but only those at cos ∈ [0.91, 0.93], not the actual FPs at cos ≥ 0.93.

**Wait — this is the opposite finding.** Re-checking the data: 49/273 v7 hn FPs have hit_score ≥ 0.93. So lowering the clip from 0.93 to 0.91 would NOT catch these FPs; it would only reject queries that AEJ already accepted (lowering precision for no recall gain).

**Verdict:** **DO NOT pursue.** The 0.93 clip is a paraphrase sweet-spot, not the hn sweet-spot. Documented for completeness so we don't re-attempt Attempt 3's B form.

---

### 2.5 [E=3, C=3, EHR upside: 0.02-0.04] **Add a time-sensitivity gate**

**Hypothesis:** looking at the v7 FPs ("closing price of X on Y", "stock price of X yesterday", "dividend payout for X"), every single one has a **time-sensitive** question pattern. If the warmup entry's question was about a SPECIFIC time but the test query is asking for a DIFFERENT time ("yesterday" vs "monday", "previous week" vs "last trading day"), the cached answer is structurally wrong.

**Concrete:**
- Add a `TimeSensitivityVerifier` that runs **before** AEJ on queries containing date/time markers
- Use spaCy's NER to detect date/time entities; compare against the cached entry's time sub_goals
- If time is in the query but not covered by the cached entry, reject the HIT

**Evidence:** spot-check on 5 v7 FPs shows every one has a temporal modifier the warmup entry doesn't have.

**Cost:** ~2 days. Need to:
1. Inspect `attrhc/decompose/schema.py` for `TimeSubGoal`
2. Add a `TimeSensitivityVerifier` (similar to `EntityOnlyVerifier`)
3. Wire it as a *pre-filter* before AEJ (NOT replacing AEJ)
4. Test on v7 test set; measure FPs caught

**Risk:** time sub-goals are noisy; "current" can mean "as of last close" or "right now". May reject paraphrases that are time-flexible ("current price" works for both today and yesterday).

---

### 2.6 [E=2, C=3, EHR upside: 0.03-0.08] **Per-entry attribute classifier (not logistic)**

**Hypothesis:** the per-entry logistic with 2 features (cos, φ_attr) is too coarse. The AEJ accepts a HIT based on `(cos, φ_attr) ≥ threshold(φ_pres=0.5)`, but it doesn't account for the **specific** attribute structure of the warmup entry. A simple classifier (e.g., random forest) trained on the (omega, phi_attr, phi_pres, sub_goal_match) features per entry might catch the entity-swap pattern better.

**Concrete:**
- For each warmup entry, train a small classifier (Random Forest, 50 trees) on the calibration data (paraphrase + hn observations)
- Use the classifier's `predict_proba()` instead of the logistic threshold
- Borderline = `0.4 ≤ P(correct | features) ≤ 0.6`

**Evidence:** 27/200 entries currently have a per-entry fit. The fitted logistic is 3 parameters on 14:1 imbalanced data — high variance. A non-parametric model would generalize better.

**Cost:** ~3 days. Includes:
1. Implement per-entry RF training in `PerEntryOnlineLearner`
2. Add feature engineering (entity Jaccard, sub-goal type overlap)
3. Retrain and evaluate on v6-v2 warmup; measure EHR
4. Wire RF as the per-entry threshold source

**Risk:** with 14:1 imbalance and 14 hn per fit-eligible entry, RF may overfit. Need to validate on held-out warmup.

---

### 2.7 [E=1, C=1, EHR upside: 0.005-0.01] **Tighten AEJ's entity weight**

**Hypothesis:** AEJ's `entity_weight=0.45, keyword_weight=0.30, attr_weight=0.25` may be mis-weighted. The 62 hn FPs share keyword structure but differ in entity; raising `entity_weight` from 0.45 to 0.55 might catch some of these.

**Concrete:**
- Single param change: `entity_weight=0.55`
- Re-run `attrhc_adaptive` and measure EHR

**Evidence:** speculative. The AEJ already catches 224/273 (82%) of v7 hn — the ones it misses all have **high surface overlap with warmup**. Whether this is an entity issue or a structural issue is unclear without feature ablation.

**Cost:** 1 hour.

**Risk:** raising `entity_weight` may reject paraphrases that legitimately share entities. Need a grid search (already done in v6v2 attempt 1 with negative result — but the param ranges were different).

---

### 2.8 [E=3, C=2, EHR upside: 0.01-0.02] **Reject "time-flexible" warmup entries that match time-specific queries**

**Hypothesis:** the warmup contains entries with timeless questions ("what is the capital of France") and entries with time-specific questions ("what was the closing price of X yesterday"). When a test query is time-specific, only the **time-specific** warmup entries should be candidates. The current system lets any warmup entry with `cos ≥ 0.93` match.

**Concrete:**
- During warmup injection, tag each entry with `time_sensitive: bool` (heuristic: has temporal NER or temporal keywords)
- During lookup, if test query has temporal markers but matched entry is `time_sensitive=False`, lower the effective threshold by 0.05 (or reject)
- Symmetric: if test query is timeless and entry is time-specific, also lower the threshold

**Evidence:** 49 v7 FPs all have time markers in the test query; we need to know if their matched warmup entry was time-specific.

**Cost:** 1-2 days. Requires:
1. Add `time_sensitive` flag to `CacheEntry` (heuristic via NER on warmup question)
2. Modify tier-2 lookup to apply the asymmetric threshold
3. Re-evaluate

**Risk:** if warmup entries are mostly time-flexible (questions like "what is X" dominate), the asymmetry may not help much.

---

## 3. Summary table

| # | Direction | Evidence | Cost | EHR upside | Priority |
|--:|---|:--:|:--:|:--:|:--:|
| 2.1 | Path 2 — LLM on high-cos risk zone | 3 | 1 | 0.02-0.05 | **P0** |
| 2.5 | Time-sensitivity gate | 3 | 2 | 0.01-0.02 | **P0** |
| 2.2 | MISS-path selective escalation | 2 | 2 | 0.01-0.03 | P1 |
| 2.3 | Per-entry uncertainty as borderline | 2 | 3 | 0.02-0.05 | P1 |
| 2.6 | Per-entry attribute classifier | 2 | 3 | 0.03-0.08 | P2 |
| 2.8 | Asymmetric time-flexible threshold | 3 | 2 | 0.01-0.02 | P2 |
| 2.7 | Tighten AEJ entity weight | 1 | 1 | 0.005-0.01 | P3 |
| 2.4 | Lower 0.93 clip ceiling (Attempt 3 B stronger) | 3 | 2 | 0.00 | **DO NOT** |

**P0** = implement first, expected highest ROI
**P1** = next round
**P2** = research track, implement when time permits
**P3** = speculative, low upside, low cost (worth doing if bored)
**DO NOT** = empirically refuted

---

## 4. The single highest-leverage bet

**Direction 2.1 (Path 2 LLM on high-cos risk zone) is the one to bet on.**

Why:
- The data says: 49 v7 FPs + 13 v6v2 FPs all have hit_score ≥ 0.93
- Cortex already proves the LLM can fix these (cortex: 0.253 EHR, 291 LLM calls)
- We can do better than cortex by *not* calling the LLM on the 200+ paraphrases that AEJ accepts at cos < 0.93 (cortex calls LLM on all of them)
- The implementation is 90% code reuse from Attempt 5; ~2 hours work

**Predicted outcome:** EHR 0.15-0.20 with 100-150 LLM calls. Beats attrhc_static (0.147) and approaches cortex (0.253) at half the cost. If the prediction holds, this becomes the new "default adaptive" system.

**The bet has a clear falsifier:** if the LLM still agrees with AEJ on cos ≥ 0.93 hn FPs (because the LLM is fooled by structural similarity the same way AEJ is), then selective LLM is *fundamentally* not the right tool for hn rejection, and we should move to Direction 2.5 (time-sensitivity) or 2.6 (per-entry RF).

---

## 5. What this doc is *not*

- **Not a plan.** Each direction would need its own brainstorm → design → plan cycle (per the superpowers workflow).
- **Not exhaustive.** A more comprehensive scan would consider: novel rejection rate (8.5% FPs that attrhc_static doesn't have), Cortex-style *content*-based LLM verification (different from entity-swap LLM), and integration with the vCache paper's *kernel* approach.
- **Not validated.** All EHR upsides are estimates from the data; actual numbers require running the experiment.

For the next concrete step, recommend: **implement Direction 2.1, run the experiment, and re-validate the 49 v7 FPs against the LLM verdicts**. If the LLM flips even 30/49 of them, we have a path to EHR ≥ 0.18.
