# Path 2 LLM Escalation on High-cos Risk Zone Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a new experiment system `attrhc_adaptive_path2` that escalates to an LLM when the cache HIT has `cos ≥ 0.93` AND AEJ rejects. The LLM verdict gates the served answer (real intervention, not counterfactual). Predicted EHR 0.15-0.20 with ~100-150 LLM calls, vs cortex's 0.253 with 291 calls.

**Architecture:** Reuse `SelectiveLLMVerifier` from [Attempt 5](2026-06-09-future-directions.md) but redefine the borderline as "high cos" rather than "borderline". Most importantly, the LLM verdict must gate the served answer — when LLM rejects, fall through to the MISS path (Skyline RAG + answer gen).

**Tech Stack:** Python 3.11, openai_compat (LLM judge), pytest

---

## Background & design rationale

**Where the EHR gap actually lives** (from future-directions.md §1):
- 49 v7 high_cos_hn FPs all have `hit_score ≥ 0.93` — they are NOT in Attempt 5's `(cos ∈ [0.85, 0.95] ∧ φ_attr ∈ [0.3, 0.6])` borderline zone.
- The hn signal is at the **high end** of cosine, where AEJ is most confident — these FPs share *structure* with warmup entries (e.g. "closing price of X on Y") but differ in *entity* (different stock ticker, different time).

**Why Path 2 should work where Attempt 5 didn't:**
- Attempt 5 escalated on `cos ∈ [0.85, 0.95] ∧ φ_attr ∈ [0.3, 0.6]`. AEJ was uncertain in that zone, so LLM agreed with AEJ. **No information gap.**
- Path 2 escalates on `cos ≥ 0.93` (high-cos risk zone). AEJ is **confident** here, but the FPs are entity/time swaps that an LLM can disambiguate. **Real information gap.**

**Why this can beat cortex at lower LLM cost:**
- Cortex calls LLM on all 291 HITs (including obvious paraphrases at cos < 0.85 that AEJ accepts with high confidence).
- Path 2 calls LLM only on ~150 HITs with `cos ≥ 0.93` AND AEJ-rejects. The clear paraphrases (cos < 0.93) get cached answer for free.
- Same paraphrase pass-through (AEJ accepts obvious ones).

**Why this is a real intervention, not counterfactual:**
- Attempt 5's `attrhc_adaptive_escalation` ran the LLM on the HIT path but **did not gate the served answer** (see `exp_msmarco_balanced.py:1182-1188`). EHR was structurally immune to the LLM verdict.
- Path 2: when LLM says "this cached answer is wrong", we **fall through to the MISS path** (Skyline RAG + answer gen). When LLM says "cached answer is right", we keep the HIT. The LLM verdict **directly** affects the served answer and the `hit` flag.

---

## File map

| File | Role | Change |
|---|---|---|
| `experiments/exp_msmarco_balanced.py` | `AttrHCAdaptiveRunner.run()` HIT path | Branch on `cos ≥ 0.93 AND AEJ-reject`; if LLM also rejects, fall through to MISS |
| `experiments/exp_v7_main.py` | Experiment driver | Add `attrhc_adaptive_path2` config + 1 CLI flag pair |
| `scripts/run_v6v2_main_attrhc_path2.sh` | NEW | Plan-B re-run launcher |

**Reuse 100% from Attempt 5:**
- `SelectiveLLMVerifier` class — no changes needed; just construct it with the new borderline params
- `Verifier` Protocol with `features` kwarg — already extended
- `custom_verifier` injection point on `AttrHCAdaptiveRunner` — already added

---

### Task 1: Add a `mode` parameter to `SelectiveLLMVerifier` (or a new constructor)

**Files:**
- Modify: `attrhc/verifier/aej.py` (SelectiveLLMVerifier)
- Test: `tests/test_verifier.py`

**Approach:** Add an alternative constructor `from_high_cos_zone()` (or extend `__init__` with a `mode` param) that uses the high-cos risk definition: borderline = `cos ≥ cos_min` (default 0.93), no φ_attr constraint. This keeps the Attempt 5 borderline class working and adds a new "risk zone" mode.

**Alternative simpler approach:** Just construct `SelectiveLLMVerifier` with the new params. The existing class already supports any (cos_min, cos_max, phi_attr_min, phi_attr_max) — we just need to **call it differently** for Path 2. Specifically:
- `cos_min=0.93, cos_max=2.0` (no upper bound)
- `phi_attr_min=-1.0, phi_attr_max=2.0` (no constraint)

This is simpler than adding a new mode. **Adopt this approach.**

**Steps:**
- [ ] No code change needed — `SelectiveLLMVerifier` already supports arbitrary threshold ranges.
- [ ] Add a unit test that demonstrates the "high-cos risk zone" usage with `cos_min=0.93, cos_max=2.0, phi_attr_min=-1, phi_attr_max=2` to ensure the semantics are correct (no LLM when cos < 0.93, even if phi_attr is in a "borderline" range).
- [ ] Verify the test passes: `pytest tests/test_verifier.py -v`
- [ ] Commit: `test(verifier): add high-cos risk zone variant test for SelectiveLLMVerifier`

---

### Task 2: Modify the HIT path in `AttrHCAdaptiveRunner.run()` to gate the served answer

**Files:**
- Modify: `experiments/exp_msmarco_balanced.py:1175-1223` (HIT-path block)

**Design decision:** This is the heart of Path 2. The new HIT-path logic:

```python
if t2.state == LookupState.ALL:
    # Stage 1: phi-gated pseudo-positive feedback (no change)
    if (t2.entry is not None and t2.phi >= self._PHI_POS and t2.phi_pres >= self._PHI_PRES_POS
            and self.learner_mode == "adaptive"):
        self.learner.update(t2.entry, t2.features, True)

    # Stage 2: re-retrieve evidence and run AEJ (existing path)
    n_aej_rejected = 0
    retrieve_ms = 0.0
    aej_accepted = True  # default to "AEJ would have accepted"
    try:
        t_ret_h = time.time()
        sg_emb_h = self._encode_sub_goals(decomp.sub_goals)
        doc_hits_h = self.retriever.retrieve_for_subgoals(
            list(decomp.sub_goals), sg_emb_h, query_emb, top_k=self.top_k,
        )
        retrieve_ms = (time.time() - t_ret_h) * 1000.0
        doc_texts_h = [d.text for d, _ in doc_hits_h]
        if doc_texts_h:
            correct_h, _ = self.verifier.judge(
                t2.entry.answer if t2.entry is not None else (t2.answer or ""),
                doc_texts_h, list(decomp.sub_goals),
                features=t2.features,
            )
            n_aej_rejected = 0 if correct_h else 1
            aej_accepted = correct_h
    except Exception as exc:
        log.warning("HIT-path AEJ verification error: %s", exc)

    # Stage 3: PATH 2 INTERVENTION — when AEJ rejects in the high-cos risk
    # zone, escalate to LLM. If LLM also rejects, fall through to MISS path.
    escalated_to_miss = False
    llm_judge_ms = 0.0
    llm_judge_prompt_tokens = 0
    llm_judge_completion_tokens = 0
    if not aej_accepted:
        # verifier is SelectiveLLMVerifier; it will only call LLM when
        # features are in the configured risk zone
        # Re-call verifier; if it still says no, this is a confirmed FP
        # Note: AEJ was just called above; the second call lets the
        # SelectiveLLMVerifier increment its LLM call counter and
        # return the final verdict (LLM's, if escalated)
        try:
            t_judge = time.time()
            correct_final, score_final = self.verifier.judge(
                t2.entry.answer if t2.entry is not None else (t2.answer or ""),
                doc_texts_h, list(decomp.sub_goals),
                features=t2.features,
            )
            llm_judge_ms = (time.time() - t_judge) * 1000.0
            if not correct_final:
                escalated_to_miss = True
        except Exception as exc:
            log.warning("HIT-path LLM escalation error: %s", exc)
            # If escalation fails, fall through to MISS (conservative)
            escalated_to_miss = True

    if escalated_to_miss:
        # Fall through to MISS path: Skyline RAG + answer gen
        # (re-use the same code as the MISS branch below; factor into a
        # helper if it gets too long)
        ...

    # Return HIT result (existing)
    return {...}
```

**Implementation note:** the cleanest way to avoid massive code duplication is to refactor: extract the MISS-path's "Skyline RAG + answer gen" into a helper method `_serve_miss(query, query_emb, decomp, t2)` that returns a result dict. Then the HIT path can call it on `escalated_to_miss`.

**Steps:**
- [ ] Read the existing MISS-path code in `exp_msmarco_balanced.py:1225-1280` to understand the full MISS logic (including the AEJ feedback loop at line 1249-1261).
- [ ] Refactor: extract a `_serve_miss(...)` helper method that takes `(query, query_emb, decomp, t2)` and returns a result dict.
- [ ] Replace the inline MISS code with a call to `_serve_miss(...)`.
- [ ] In the HIT path: add the Stage 3 escalation logic. If `escalated_to_miss`, call `_serve_miss(...)` and return its result.
- [ ] Run existing tests: `pytest tests/test_verifier.py tests/test_aej.py tests/test_tier2_lookup.py tests/test_warmup_calibrator.py -q`. **All 42 should still pass** (no new system is run; this is a refactor + new behavior gated on a new system flag).
- [ ] Commit: `refactor(adaptive): extract _serve_miss helper + add Path 2 escalation hook in HIT path (gated on custom_verifier)`

---

### Task 3: Add `--path2-cos-min` CLI flag and the `attrhc_adaptive_path2` system to v7 main

**Files:**
- Modify: `experiments/exp_v7_main.py` (parse_args + systems list + new block)

**Steps:**
- [ ] Add `--path2-cos-min` flag with default 0.93 in `parse_args()` (after the `--escalation-phi-attr-max` flag).
- [ ] Add `"attrhc_adaptive_path2"` to the help text's systems list (13 → 14 systems).
- [ ] Add `"attrhc_adaptive_path2"` to the `all_systems` list at line 354-358.
- [ ] Add a new block right after `attrhc_adaptive_escalation` that mirrors it but:
  - Constructs `SelectiveLLMVerifier` with `cos_min=args.path2_cos_min, cos_max=2.0, phi_attr_min=-1.0, phi_attr_max=2.0` (no upper bound on cos, no constraint on φ_attr)
  - Logs the configured risk zone at the start
  - Wires it as `custom_verifier=path2_v`
- [ ] Verify: `python -m experiments.exp_v7_main --help 2>&1 | grep -A 1 path2`
- [ ] Commit: `feat(exp): add attrhc_adaptive_path2 system — LLM on high-cos AEJ reject`

---

### Task 4: Add the launcher script

**Files:**
- Create: `scripts/run_v6v2_main_attrhc_path2.sh`

Mirror `scripts/run_v6v2_main_attrhc_escalation.sh` but with `--systems attrhc_adaptive_path2 --path2-cos-min 0.93`.

**Steps:**
- [ ] Create the script.
- [ ] `chmod +x scripts/run_v6v2_main_attrhc_path2.sh`
- [ ] Commit: `feat(scripts): add run_v6v2_main_attrhc_path2.sh launcher`

---

### Task 5: Run the experiment + compute EHR

**Steps:**
- [ ] Launch: `nohup bash scripts/run_v6v2_main_attrhc_path2.sh > /tmp/path2_launch.log 2>&1 &`
- [ ] Wait ~10-15 min. Monitor with: `tail -f logs/v6_v2_main/attrhc_adaptive_path2_rerun.log`.
- [ ] Verify completion: `ps -p $(cat logs/v6_v2_main/attrhc_adaptive_path2_rerun.pid) >/dev/null 2>&1 && echo RUNNING || echo DONE`.
- [ ] Compute EHR using the same per-stratum code as Attempt 5.
- [ ] **Compare to baselines**:
  - attrhc_adaptive (0.1237, 0 LLM calls)
  - cortex (0.253, 291 LLM calls)
  - attrhc_adaptive_escalation (0.1237, 10 LLM calls — negative)
  - **attrhc_adaptive_path2 (??, ~150 LLM calls — predicted)**
- [ ] **Critical check**: look at the v7 high_cos_hn FPs from `attrhc_adaptive` and see how many of them got **rejected** by the LLM and fell through to MISS. If the LLM flips even 30/49 of them, this direction is validated.

**Steps:**
- [ ] After computing EHR, commit: `feat(exp): run attrhc_adaptive_path2 — Path 2 LLM on high-cos AEJ reject`

---

### Task 6: Update the report

**Files:**
- Modify: `docs/experiments/2026-06-08-v6v2-main-eval-results.md`

**Steps:**
- [ ] Add a new row in the "Subsequent experiments" table after Attempt 5:
  ```
  | **6. A + B + 2D + Path 2 LLM** (TBD) | escalate to LLM on cos ≥ 0.93 ∧ AEJ-reject; LLM verdict gates served answer | X.XXX | X.XXX | X.XXX | **X.XXXX** | **+X.XXXX** (TBD) |
  ```
- [ ] Add a new "Attempt 6" subsection after Attempt 5 with:
  - Hypothesis (cite future-directions.md §2.1)
  - Implementation summary (reference SelectiveLLMVerifier reuse, custom_verifier injection, _serve_miss refactor)
  - Result (from Task 5)
  - Verdict (compare to Attempt 5 and to cortex)
- [ ] Add a new row in the cross-system comparison table after `attrhc_adaptive_escalation`.
- [ ] Add a new row in the LLM cost table.
- [ ] Commit: `docs: add Attempt 6 (Path 2 LLM on high-cos risk zone) — {result}`

---

## Self-review checklist

- [ ] Spec coverage: Plan covers (1) verifier reuse, (2) HIT-path refactor + escalation, (3) CLI + system, (4) launcher, (5) run, (6) report.
- [ ] No placeholders: code blocks are complete (no "TBD" outside result-pending sections).
- [ ] Type consistency: `_serve_miss(...)` returns same shape as MISS-path result dict.
- [ ] Backward compat: `AttrHCAdaptiveRunner._serve_miss` is a new private method; all existing call sites continue to use the inline MISS code (refactor only).
- [ ] The Stage 3 escalation does NOT change behavior for non-Path-2 systems: when `custom_verifier` is None (the default), AEJ is the verifier, and AEJ ignores the second call's result (it would give the same verdict). To be safe, gate the Stage 3 escalation on `isinstance(self.verifier, SelectiveLLMVerifier)`.
- [ ] The second `self.verifier.judge(...)` call is a known extra cost (~50-100ms per HIT in the high-cos risk zone) — acceptable trade-off for the EHR gain.
- [ ] The MISS-path LLM feedback loop (lines 1254-1261) still runs with `features=t2.features` — after Attempt 5's fix, this is correct.

---

## Risk register

- **R1**: LLM agrees with AEJ on entity/time swaps (LLM is also fooled by structural similarity). *Mitigation*: monitor the per-query `n_aej_escalated` and `n_aej_rescued` counters; if rescued is near zero, the LLM is not adding information.
- **R2**: The Stage 3 second `verifier.judge(...)` call wastes an LLM call on the no-escalation path. *Mitigation*: only call when `not aej_accepted`; SelectiveLLMVerifier decides whether to actually invoke the LLM.
- **R3**: LLM verdict is biased (caches tend to favor LLM-accept for short answers). *Mitigation*: compare to the LLMJudgeVerifier baseline (cortex) — if Path 2 is much worse, prompt-engineer the LLM.
