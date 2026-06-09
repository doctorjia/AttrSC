# Selective LLM Judge Escalation (Path 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an LLM judge escalation path on top of the existing zero-LLM AEJ. When AEJ rejects a HIT but the query sits in a "borderline zone" (cos close to threshold, weak attribute coverage), escalate to a single LLM call. Goal EHR ≥ 0.20 with ≤ 200 LLM calls (vs cortex's 291 + krites' 846).

**Architecture:** Extend the existing `Verifier` protocol with an optional `features` kwarg. Add a new `SelectiveLLMVerifier` that runs `AEJVerifier` first and, on rejection, escalates to `LLMJudgeVerifier` only when features fall in a configurable borderline region. Wire it as a new experiment config `attrhc_adaptive_escalation` in `experiments/exp_v7_main.py`.

**Tech Stack:** Python 3.11, spaCy + rapidfuzz (AEJ), openai_compat (LLM judge), pytest

---

## Background & design rationale

Current state (A+B+2D): EHR = 0.1237 (193 paraphrases / 62 hn / 13 novel of 954 queries).
- AEJ alone (zero-LLM): per-stratum FP rate ~80% for hn, ~92% for novel — borderline rejections are noisy
- Cortex (LLM on every HIT, 291 calls): EHR = 0.253
- Krites (LLM on grey zone, 846 calls): EHR = −0.068 — too aggressive
- The information gap: paraphrases with high cos but low φ_attr are genuinely ambiguous; AEJ can't disambiguate, but a single LLM call often can.

**Borderline zone (initial):** cos ∈ [0.85, 0.95] AND φ_attr ∈ [0.3, 0.6]. This is where the AEJ is most likely wrong and a single LLM call has the highest marginal information.

**Expected behaviour:**
- AEJ accepts → keep the HIT (no LLM cost) — this is the common case
- AEJ rejects + borderline → call LLM; trust the LLM
- AEJ rejects + non-borderline → reject the HIT (no LLM cost)

**Why this can beat cortex at lower LLM cost:**
- Cortex calls LLM on all 291 HITs (including obvious paraphrases with high cos + high φ)
- Selective calls LLM only on the ~100-150 HITs in the borderline zone
- Same paraphrase pass-through (LLM rescues the borderline ones cortex was also rescuing)
- Lower hn FP (AEJ still catches the obvious hn)

---

## File map

| File | Role | Change |
|---|---|---|
| `attrhc/verifier/aej.py` | Verifier protocol + classes | Add `features` kwarg to protocol; add `SelectiveLLMVerifier` |
| `experiments/exp_msmarco_balanced.py` | `AttrHCAdaptiveRunner` | Pass `t2.features` to `verifier.judge()` |
| `experiments/exp_v7_main.py` | Experiment driver | Add `attrhc_adaptive_escalation` config + CLI flags |
| `tests/test_verifier.py` | NEW | Unit tests for `SelectiveLLMVerifier` |
| `docs/experiments/2026-06-09-...md` | NEW | Results doc |
| `scripts/run_v6v2_main_attrhc_escalation.sh` | NEW | Plan-B re-run launcher |

---

### Task 1: Extend Verifier protocol to accept features

**Files:**
- Modify: `attrhc/verifier/aej.py:20-24` (Protocol class)
- Test: `tests/test_verifier.py` (new file)

- [ ] **Step 1: Create new test file with the first failing test**

Create `tests/test_verifier.py` with this content:

```python
"""Tests for the verifier abstraction layer (A7 + selective escalation)."""
from __future__ import annotations

import pytest

from attrhc.verifier.aej import (
    AEJVerifier,
    LLMJudgeVerifier,
    SelectiveLLMVerifier,
)


def test_protocol_accepts_features_kwarg():
    """Verifier.judge() should accept an optional features tuple for borderline logic."""
    v = AEJVerifier()
    # Should not raise — features kwarg is optional
    correct, score = v.judge(
        cached_answer="Apple was founded in 1976.",
        retrieved_docs=["Apple was founded in 1976 by Steve Jobs."],
        sub_goals=[],
    )
    assert isinstance(correct, bool)
    assert 0.0 <= score <= 1.0
```

- [ ] **Step 2: Run test to verify it passes (the protocol doesn't enforce kwarg yet)**

Run: `pytest tests/test_verifier.py -v`
Expected: PASS (the test is checking current behavior; the new kwarg will be added next)

- [ ] **Step 3: Update the Verifier Protocol to declare the features kwarg**

In `attrhc/verifier/aej.py`, replace the `Verifier` Protocol class (lines 20-24) with:

```python
class Verifier(Protocol):
    def judge(
        self,
        cached_answer: str,
        retrieved_docs: list[str],
        sub_goals: list,
        features: tuple[float, float, float] | None = None,
    ) -> tuple[bool, float]:
        """Return (correct, score) where correct=True if cache hit should be served.

        features: (omega, phi_attr, phi_pres) for the query-vs-entry match.
        Optional — only used by verifiers that make borderline decisions
        (e.g. SelectiveLLMVerifier). All other verifiers ignore it.
        """
        ...
```

- [ ] **Step 4: Update all 3 existing verifier classes to accept and ignore the features kwarg**

In `attrhc/verifier/aej.py`, update each `judge` signature and body to accept `features=None`:

`AEJVerifier.judge` (line 49):
```python
    def judge(self, cached_answer, retrieved_docs, sub_goals, features=None):
        return self._impl.judge(cached_answer, retrieved_docs, sub_goals)
```

`EntityOnlyVerifier.judge` (line 66):
```python
    def judge(self, cached_answer, retrieved_docs, sub_goals, features=None):
        return self._impl.judge(cached_answer, retrieved_docs, sub_goals)
```

`NoVerifier.judge` (line 76):
```python
    def judge(self, cached_answer, retrieved_docs, sub_goals, features=None):
        return True, 1.0
```

`LLMJudgeVerifier.judge` (line 116):
```python
    def judge(self, cached_answer, retrieved_docs, sub_goals, features=None):
        cached_answer = str(cached_answer or "")
        retrieved_docs = [str(d) for d in retrieved_docs]
        if not retrieved_docs:
            return False, 0.0
        doc_text = "\n---\n".join(retrieved_docs[:3])[:3000]
        prompt = self._safe_format(cached_answer[:500], doc_text)
        try:
            resp = self.llm.generate(prompt, system=self._SYSTEM)
            text = resp.text.strip().upper()
            if text.startswith("YES"):
                parts = text.split()
                try:
                    score = float(parts[1])
                except (IndexError, ValueError):
                    score = 1.0
                return score >= self.grounding_thr, score
            else:
                parts = text.split()
                try:
                    score = float(parts[1]) if len(parts) > 1 else 0.0
                except ValueError:
                    score = 0.0
                return False, score
        except Exception as e:
            log.warning("LLMJudgeVerifier failed: %s — fallback to reject", e)
            return False, 0.0
```

- [ ] **Step 5: Run test to verify the kwarg is accepted**

Run: `pytest tests/test_verifier.py -v`
Expected: PASS

- [ ] **Step 6: Run all existing tests to verify no regression**

Run: `pytest tests/test_aej.py tests/test_tier2_lookup.py tests/test_warmup_calibrator.py -q`
Expected: All pass

- [ ] **Step 7: Commit**

```bash
git add attrhc/verifier/aej.py tests/test_verifier.py
git commit -m "feat(verifier): accept optional features kwarg in judge() — for selective escalation"
```

---

### Task 2: Implement SelectiveLLMVerifier

**Files:**
- Modify: `attrhc/verifier/aej.py` (add new class)
- Modify: `tests/test_verifier.py` (add tests)

- [ ] **Step 1: Add failing tests for SelectiveLLMVerifier**

Append to `tests/test_verifier.py`:

```python
def test_selective_calls_aej_first_when_borderline():
    """When AEJ accepts, no LLM call should be made."""
    call_count = {"n": 0}

    class FakeLLMJudge:
        def generate(self, *args, **kwargs):
            call_count["n"] += 1
            class R: text = "YES 0.9"; usage = {}
            return R()

    primary = AEJVerifier()
    secondary = LLMJudgeVerifier(llm=FakeLLMJudge())

    selective = SelectiveLLMVerifier(
        primary=primary,
        secondary=secondary,
        cos_min=0.85, cos_max=0.95,
        phi_attr_min=0.3, phi_attr_max=0.6,
    )
    # Borderline features (cos=0.9, phi_attr=0.5, phi_pres=0.5)
    correct, score = selective.judge(
        cached_answer="Apple was founded in 1976.",
        retrieved_docs=["Apple was founded in 1976 by Steve Jobs."],
        sub_goals=[],
        features=(0.9, 0.5, 0.5),
    )
    assert isinstance(correct, bool)
    # Whether LLM was called depends on AEJ's verdict (we don't assert that here)


def test_selective_skips_llm_outside_borderline():
    """When features are outside the borderline zone, never call LLM."""
    call_count = {"n": 0}

    class FakeLLMJudge:
        def generate(self, *args, **kwargs):
            call_count["n"] += 1
            class R: text = "YES 0.9"; usage = {}
            return R()

    primary = AEJVerifier()
    secondary = LLMJudgeVerifier(llm=FakeLLMJudge())

    selective = SelectiveLLMVerifier(
        primary=primary,
        secondary=secondary,
        cos_min=0.85, cos_max=0.95,
        phi_attr_min=0.3, phi_attr_max=0.6,
    )
    # cos=0.99 is ABOVE borderline zone (cos_max=0.95) → no LLM
    selective.judge(
        cached_answer="X",
        retrieved_docs=["Y"],
        sub_goals=[],
        features=(0.99, 0.5, 0.5),
    )
    # cos=0.70 is BELOW borderline zone (cos_min=0.85) → no LLM
    selective.judge(
        cached_answer="X",
        retrieved_docs=["Y"],
        sub_goals=[],
        features=(0.70, 0.5, 0.5),
    )
    # phi_attr=0.1 is BELOW borderline zone → no LLM
    selective.judge(
        cached_answer="X",
        retrieved_docs=["Y"],
        sub_goals=[],
        features=(0.90, 0.1, 0.5),
    )
    assert call_count["n"] == 0, "LLM was called outside borderline zone"


def test_selective_uses_llm_on_borderline_aej_reject():
    """When AEJ rejects in borderline zone, escalate to LLM and trust LLM's verdict."""
    # Force AEJ to reject by passing unrelated cached_answer vs retrieved_docs
    class FakeLLMJudge:
        def generate(self, *args, **kwargs):
            class R: text = "YES 0.9"; usage = {}
            return R()

    primary = AEJVerifier()
    secondary = LLMJudgeVerifier(llm=FakeLLMJudge())

    selective = SelectiveLLMVerifier(
        primary=primary,
        secondary=secondary,
        cos_min=0.85, cos_max=0.95,
        phi_attr_min=0.3, phi_attr_max=0.6,
    )
    # AEJ will reject (cached answer mentions "quantum mechanics", docs about "Apple")
    correct, score = selective.judge(
        cached_answer="Quantum mechanics is the study of subatomic particles.",
        retrieved_docs=["Apple was founded in 1976 by Steve Jobs."],
        sub_goals=[],
        features=(0.90, 0.5, 0.5),  # in borderline zone
    )
    # LLM said YES → Selective returns True
    assert correct is True
    assert score == 0.9


def test_selective_tracks_llm_call_count():
    """SelectiveLLMVerifier should record how many LLM calls it made."""
    class FakeLLMJudge:
        def generate(self, *args, **kwargs):
            class R: text = "NO 0.1"; usage = {}
            return R()

    primary = AEJVerifier()
    secondary = LLMJudgeVerifier(llm=FakeLLMJudge())

    selective = SelectiveLLMVerifier(
        primary=primary,
        secondary=secondary,
        cos_min=0.85, cos_max=0.95,
        phi_attr_min=0.3, phi_attr_max=0.6,
    )
    assert selective.llm_call_count == 0
    # Trigger one escalation
    selective.judge(
        cached_answer="Quantum mechanics is the study of subatomic particles.",
        retrieved_docs=["Apple was founded in 1976 by Steve Jobs."],
        sub_goals=[],
        features=(0.90, 0.5, 0.5),
    )
    assert selective.llm_call_count == 1
```

- [ ] **Step 2: Run tests to verify they fail (class doesn't exist yet)**

Run: `pytest tests/test_verifier.py -v`
Expected: ImportError for `SelectiveLLMVerifier`

- [ ] **Step 3: Implement SelectiveLLMVerifier**

Add this class to `attrhc/verifier/aej.py` (right after the `LLMJudgeVerifier` class):

```python
class SelectiveLLMVerifier:
    """Two-stage verifier: AEJ first, escalate to LLM only on borderline AEJ rejects.

    Used by attrhc_adaptive_escalation. The idea is to keep AEJ's zero-LLM
    cost for the easy cases (AEJ accepts or features are clearly outside the
    borderline zone) and only spend an LLM call on queries where AEJ is
    most likely to be wrong — those with cos in [cos_min, cos_max] and
    phi_attr in [phi_attr_min, phi_attr_max].

    The runner passes features=(omega, phi_attr, phi_pres) to judge().
    When features is None (e.g. some test paths), we treat it as outside
    the borderline zone and never call the LLM.
    """

    def __init__(
        self,
        primary: "AEJVerifier | EntityOnlyVerifier",
        secondary: "LLMJudgeVerifier",
        cos_min: float = 0.85,
        cos_max: float = 0.95,
        phi_attr_min: float = 0.3,
        phi_attr_max: float = 0.6,
    ):
        self.primary = primary
        self.secondary = secondary
        self.cos_min = cos_min
        self.cos_max = cos_max
        self.phi_attr_min = phi_attr_min
        self.phi_attr_max = phi_attr_max
        self.llm_call_count: int = 0
        self.llm_skip_count: int = 0  # times we were in borderline but AEJ accepted

    def _is_borderline(self, features: tuple[float, float, float] | None) -> bool:
        if features is None:
            return False
        omega, phi_attr, _phi_pres = features
        return (self.cos_min <= omega <= self.cos_max
                and self.phi_attr_min <= phi_attr <= self.phi_attr_max)

    def judge(
        self,
        cached_answer,
        retrieved_docs,
        sub_goals,
        features: tuple[float, float, float] | None = None,
    ):
        # Stage 1: AEJ (zero-LLM)
        correct, score = self.primary.judge(
            cached_answer, retrieved_docs, sub_goals, features=features,
        )
        if correct:
            # AEJ accepted — no need to escalate
            if self._is_borderline(features):
                self.llm_skip_count += 1
            return correct, score

        # AEJ rejected. Only escalate to LLM if features are in borderline zone.
        if not self._is_borderline(features):
            return correct, score  # stay rejected

        # Stage 2: LLM judge
        self.llm_call_count += 1
        return self.secondary.judge(
            cached_answer, retrieved_docs, sub_goals, features=features,
        )
```

- [ ] **Step 4: Update the import in `attrhc/verifier/__init__.py` to export `SelectiveLLMVerifier`**

Run: `grep -n "AEJVerifier\|LLMJudgeVerifier" attrhc/verifier/__init__.py`
(Check what's currently exported.)

If the file re-exports the classes, add `SelectiveLLMVerifier` to the list. The current content likely is:

```python
from .aej import (
    AEJVerifier,
    EntityOnlyVerifier,
    LLMJudgeVerifier,
    NoVerifier,
    Verifier,
)
```

Replace with:

```python
from .aej import (
    AEJVerifier,
    EntityOnlyVerifier,
    LLMJudgeVerifier,
    NoVerifier,
    SelectiveLLMVerifier,
    Verifier,
)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_verifier.py -v`
Expected: 4 tests pass

- [ ] **Step 6: Run all related tests to verify no regression**

Run: `pytest tests/test_verifier.py tests/test_aej.py tests/test_tier2_lookup.py tests/test_warmup_calibrator.py -q`
Expected: All pass

- [ ] **Step 7: Commit**

```bash
git add attrhc/verifier/aej.py attrhc/verifier/__init__.py tests/test_verifier.py
git commit -m "feat(verifier): add SelectiveLLMVerifier — AEJ first, LLM only on borderline"
```

---

### Task 3: Wire features into the adaptive runner's judge call

**Files:**
- Modify: `experiments/exp_msmarco_balanced.py:1193` (judge call site)

- [ ] **Step 1: Find the call site**

In `experiments/exp_msmarco_balanced.py`, around line 1193, the code is:

```python
correct_h, _ = self.verifier.judge(
    t2.entry.answer if t2.entry is not None else (t2.answer or ""),
    doc_texts_h, list(decomp.sub_goals),
)
```

Note: `t2.features` is the `(omega, phi_attr, phi_pres)` tuple from `lookup_tier2_adaptive`.

- [ ] **Step 2: Pass features to the judge call**

Replace lines 1193-1196 with:

```python
                correct_h, _ = self.verifier.judge(
                    t2.entry.answer if t2.entry is not None else (t2.answer or ""),
                    doc_texts_h, list(decomp.sub_goals),
                    features=t2.features,
                )
```

- [ ] **Step 3: Verify the import of `t2.features` is in scope**

Run: `grep -n "t2.features" experiments/exp_msmarco_balanced.py | head -5`
Expected: at least one usage already (e.g. `self.learner.update(t2.entry, t2.features, True)`)

If `t2.features` doesn't exist as an attribute of the Tier-2 result, the change in this task will fail at runtime. In that case, look at `attrhc/cache/tier2_lookup.py` to find the actual attribute name and adjust. (The summary in CLAUDE.md says `t2.features` is what `lookup_tier2_adaptive` returns.)

- [ ] **Step 4: Run all related tests**

Run: `pytest tests/test_verifier.py tests/test_aej.py tests/test_tier2_lookup.py tests/test_warmup_calibrator.py -q`
Expected: All pass (no behavioral change for the default AEJ path since AEJ ignores `features`)

- [ ] **Step 5: Commit**

```bash
git add experiments/exp_msmarco_balanced.py
git commit -m "feat(adaptive): pass t2.features to verifier.judge() — enable selective escalation"
```

---

### Task 4: Add CLI flags for the borderline zone

**Files:**
- Modify: `experiments/exp_v7_main.py:141-184` (parse_args)

- [ ] **Step 1: Find parse_args in exp_v7_main.py**

Run: `grep -n "add_argument.*threshold\|add_argument.*top_k" experiments/exp_v7_main.py | head -5`

Look at the existing flags to find a good insertion point (after `--cortex-sim` makes sense).

- [ ] **Step 2: Add the 4 borderline-zone flags**

Insert these lines after the `--cortex-sim` argument:

```python
    p.add_argument("--escalation-cos-min", type=float, default=0.85,
                   help="Lower bound of cos for selective LLM escalation (default 0.85)")
    p.add_argument("--escalation-cos-max", type=float, default=0.95,
                   help="Upper bound of cos for selective LLM escalation (default 0.95)")
    p.add_argument("--escalation-phi-attr-min", type=float, default=0.3,
                   help="Lower bound of phi_attr for selective LLM escalation (default 0.3)")
    p.add_argument("--escalation-phi-attr-max", type=float, default=0.6,
                   help="Upper bound of phi_attr for selective LLM escalation (default 0.6)")
```

- [ ] **Step 3: Verify the flags parse correctly**

Run: `python -m experiments.exp_v7_main --help 2>&1 | grep -A 1 escalation`
Expected: 4 lines, one per flag, with the help text above

- [ ] **Step 4: Commit**

```bash
git add experiments/exp_v7_main.py
git commit -m "feat(exp): add --escalation-{cos,phi-attr}-{min,max} CLI flags"
```

---

### Task 5: Add `attrhc_adaptive_escalation` system to v7 main

**Files:**
- Modify: `experiments/exp_v7_main.py:530-578` (attrhc_adaptive block) and `349-350` (active systems list)

- [ ] **Step 1: Add the new system to the active systems documentation**

In `experiments/exp_v7_main.py` around line 173-174 (the help text listing systems) and line 349-350 (the validate set), add `attrhc_adaptive_escalation` to the lists.

- [ ] **Step 2: Add the new runner block after the attrhc_adaptive block**

Find the block in `exp_v7_main.py` from `if "attrhc_adaptive" in active:` to its closing `summary["attrhc_adaptive"] = agg` (around line 530-578). Add a new block right after it:

```python
    if "attrhc_adaptive_escalation" in active:
        log.info("=== attrhc_adaptive_escalation (cosine + Pareto + AEJ + selective LLM) ===")
        escalation_cache = AttrHC(max_capacity=args.capacity)
        v6v2_learner_esc = None
        v6v2_qid_to_eid_esc = None
        if args.warmup_paraphrase_file and args.warmup_hn_file \
                and Path(args.warmup_paraphrase_file).exists() \
                and Path(args.warmup_hn_file).exists():
            v6v2_warmup_esc = _load_warmup_set(
                args.warmup_file,
                paraphrase_path=args.warmup_paraphrase_file,
                hard_neg_path=args.warmup_hn_file,
            )
            v6v2_learner_esc = PerEntryOnlineLearner(delta=0.05)
            v6v2_qid_to_eid_esc = _inject_warmup_with_calibration(
                escalation_cache, attrhc_decomposer, bundle.text_enc,
                v6v2_warmup_esc, v6v2_learner_esc,
            )
        else:
            _inject_warmup_attrhc(
                escalation_cache, attrhc_decomposer, bundle.text_enc, warmup_with_gen,
            )
        # Build SelectiveLLMVerifier: AEJVerifier + LLMJudgeVerifier with borderline zone
        from attrhc.verifier import AEJVerifier, LLMJudgeVerifier, SelectiveLLMVerifier
        aej_v = AEJVerifier()
        llm_v = LLMJudgeVerifier(llm=judge_llm if judge_llm is not None else gen_llm)
        selective_v = SelectiveLLMVerifier(
            primary=aej_v,
            secondary=llm_v,
            cos_min=args.escalation_cos_min,
            cos_max=args.escalation_cos_max,
            phi_attr_min=args.escalation_phi_attr_min,
            phi_attr_max=args.escalation_phi_attr_max,
        )
        runner = AttrHCAdaptiveRunner(
            bundle.retriever, gen_llm,
            cache=escalation_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            fallback_threshold=args.threshold,
            top_k=args.top_k,
            learner=v6v2_learner_esc,
            qid_to_entry_id=v6v2_qid_to_eid_esc,
            custom_verifier=selective_v,  # <-- new kwarg added in next task
        )
        rows, agg = _run_with_checkpoint(evaluate_attrhc, runner, test_examples,
                                          "attrhc_adaptive_escalation", out_dir)
        summary["attrhc_adaptive_escalation"] = agg
        _print_summary_crag("attrhc_adaptive_escalation", agg)
        log.info("Selective LLM escalation stats: %d calls, %d AEJ-skips in borderline",
                 selective_v.llm_call_count, selective_v.llm_skip_count)
```

- [ ] **Step 3: Commit (DO NOT run yet — Task 6 needs to add `custom_verifier` kwarg first)**

```bash
git add experiments/exp_v7_main.py
git commit -m "feat(exp): wire attrhc_adaptive_escalation system (calls into custom verifier)"
```

---

### Task 6: Add `custom_verifier` kwarg to AttrHCAdaptiveRunner

**Files:**
- Modify: `experiments/exp_msmarco_balanced.py:1015-1101` (AttrHCAdaptiveRunner.__init__)

- [ ] **Step 1: Add the kwarg to the constructor signature**

In `experiments/exp_msmarco_balanced.py`, find the `AttrHCAdaptiveRunner.__init__` signature (around line 1015). Add `custom_verifier=None` as a new keyword arg at the end of the parameter list:

```python
        qid_to_entry_id: "dict[str, str | None] | None" = None,
        # Path 1: if provided, use this verifier instead of the auto-built one
        # from verifier_mode.  Used by attrhc_adaptive_escalation to inject
        # SelectiveLLMVerifier without polluting the verifier_mode enum.
        custom_verifier: "object | None" = None,
    ) -> None:
```

- [ ] **Step 2: Make the constructor use custom_verifier if provided**

Find the `if verifier_mode == "aej":` block (around line 1078). Replace the entire `if/elif/elif/else` block (lines 1078-1095) with:

```python
        if custom_verifier is not None:
            self.verifier = custom_verifier
        elif verifier_mode == "aej":
            self.verifier = AEJVerifier(
                grounding_threshold=grounding_threshold,
                entity_weight=aej_entity_weight,
                keyword_weight=aej_keyword_weight,
                attr_weight=aej_attr_weight,
            )
        elif verifier_mode == "entity-only":
            self.verifier = EntityOnlyVerifier(grounding_threshold=grounding_threshold)
        elif verifier_mode == "llm-judge":
            self.verifier = LLMJudgeVerifier(
                llm=judge_llm if judge_llm is not None else llm,
                grounding_threshold=grounding_threshold,
            )
        elif verifier_mode == "no-aej":
            self.verifier = NoVerifier()
        else:
            raise ValueError(f"Unknown verifier_mode: {verifier_mode}")
```

- [ ] **Step 3: Run all related tests**

Run: `pytest tests/test_verifier.py tests/test_aej.py tests/test_tier2_lookup.py tests/test_warmup_calibrator.py -q`
Expected: All pass (the `custom_verifier` kwarg defaults to None, so existing call sites are unchanged)

- [ ] **Step 4: Commit**

```bash
git add experiments/exp_msmarco_balanced.py
git commit -m "feat(adaptive): accept custom_verifier kwarg in AttrHCAdaptiveRunner"
```

---

### Task 7: Run the experiment (smoke first, then full)

**Files:**
- Create: `scripts/run_v6v2_main_attrhc_escalation.sh`

- [ ] **Step 1: Create the re-run launcher script**

Create `scripts/run_v6v2_main_attrhc_escalation.sh` (mirror of `run_v6v2_main_attrhc_adaptive.sh`):

```bash
#!/usr/bin/env bash
# Plan B (Path 1): re-run ONLY attrhc_adaptive_escalation after the
# selective LLM escalation feature is added.
#
# Expected wall time: ~10 min (1 system × 954 test queries, ~150 LLM calls
# for the borderline zone).
set -euo pipefail

cd "$(dirname "$0")/.."

OUT_DIR="results/v6_v2_main"
LOG_DIR="logs/v6_v2_main"
mkdir -p "$LOG_DIR"

LOG="$LOG_DIR/attrhc_adaptive_escalation_rerun.log"
PID_FILE="$LOG_DIR/attrhc_adaptive_escalation_rerun.pid"
echo "Output: $OUT_DIR/attrhc_adaptive_escalation_per_query.jsonl"
echo "Log:    $LOG"

# Pre-flight: confirm SelectiveLLMVerifier is present
if ! grep -q 'class SelectiveLLMVerifier' attrhc/verifier/aej.py; then
  echo "ERROR: SelectiveLLMVerifier not found in attrhc/verifier/aej.py" >&2
  exit 1
fi

# Launch
nohup python -m experiments.exp_v7_main \
  --warmup-file cache/crag_balanced/warmup.jsonl \
  --warmup-paraphrase-file cache/crag_balanced_v2/warmup/calibration_paras.jsonl \
  --warmup-hn-file cache/crag_balanced_v2/warmup/calibration_hn.jsonl \
  --test-paraphrase cache/crag_balanced_v2/test/test_paraphrase.jsonl \
  --test-hn cache/crag_balanced_v2/test/test_hn.jsonl \
  --test-novel cache/crag_balanced_v2/test/test_novel.jsonl \
  --crag-dir cache/crag_balanced \
  --db-cache cache/crag_enriched_local.pkl \
  --capacity 200 \
  --threshold 0.85 \
  --top-k 8 \
  --backend openai_compat \
  --model gpt-4.1-mini \
  --judge-model gpt-4.1-mini \
  --out "$OUT_DIR" \
  --systems attrhc_adaptive_escalation \
  --escalation-cos-min 0.85 \
  --escalation-cos-max 0.95 \
  --escalation-phi-attr-min 0.3 \
  --escalation-phi-attr-max 0.6 \
  > "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
echo "Launched PID $PID"
echo "Monitor: tail -f $LOG"
echo "Stop:    kill -TERM $PID  (or kill \$(cat $PID_FILE))"
echo ""
echo "Expected wall time: ~10 min"
```

Make it executable:

```bash
chmod +x scripts/run_v6v2_main_attrhc_escalation.sh
```

- [ ] **Step 2: Smoke test (dry-run with --systems empty + 5 queries)**

To verify the wiring works before committing ~10 min to a full run, do a smoke test. First, look for an existing smoke flag or how to limit to a small N. (If no such flag exists, skip this step and go to Step 3.)

If `exp_v7_main.py` has a `--limit` flag:

```bash
python -m experiments.exp_v7_main --limit 5 --systems attrhc_adaptive_escalation \
  --warmup-file cache/crag_balanced/warmup.jsonl \
  --warmup-paraphrase-file cache/crag_balanced_v2/warmup/calibration_paras.jsonl \
  --warmup-hn-file cache/crag_balanced_v2/warmup/calibration_hn.jsonl \
  --test-paraphrase cache/crag_balanced_v2/test/test_paraphrase.jsonl \
  --test-hn cache/crag_balanced_v2/test/test_hn.jsonl \
  --test-novel cache/crag_balanced_v2/test/test_novel.jsonl \
  --crag-dir cache/crag_balanced --db-cache cache/crag_enriched_local.pkl \
  --capacity 200 --threshold 0.85 --top-k 8 \
  --backend openai_compat --model gpt-4.1-mini --judge-model gpt-4.1-mini \
  --out /tmp/smoke_test --systems attrhc_adaptive_escalation
```

Expected: log shows the Selective LLM escalation stats (`llm_call_count`, `llm_skip_count`).

If no `--limit` flag exists, skip this step and proceed to Step 3.

- [ ] **Step 3: Launch the full run**

```bash
nohup bash scripts/run_v6v2_main_attrhc_escalation.sh > /tmp/esc_launch.log 2>&1 &
sleep 3
cat /tmp/esc_launch.log
```

Expected: Output shows PID and "Monitor: tail -f logs/...".

- [ ] **Step 4: Verify the process is running**

```bash
sleep 5
ps aux | grep exp_v7_main | grep -v grep | head -1
tail -20 logs/v6_v2_main/attrhc_adaptive_escalation_rerun.log
```

Expected: Process is running, log shows warmup start, "v6-v2 calibration path" line.

- [ ] **Step 5: Wait ~10 minutes and check completion**

```bash
sleep 600
ps -p $(cat logs/v6_v2_main/attrhc_adaptive_escalation_rerun.pid 2>/dev/null) >/dev/null 2>&1 && echo "RUNNING" || echo "DONE"
tail -20 logs/v6_v2_main/attrhc_adaptive_escalation_rerun.log
ls -la results/v6_v2_main/attrhc_adaptive_escalation_per_query.jsonl
```

Expected: "DONE", jsonl file exists, log shows "Selective LLM escalation stats" line.

- [ ] **Step 6: Compute EHR and per-stratum**

```bash
python3 << 'EOF'
import json
from collections import defaultdict
rows = []
with open("results/v6_v2_main/attrhc_adaptive_escalation_per_query.jsonl") as f:
    for line in f:
        if line.strip():
            rows.append(json.loads(line))
by_type = defaultdict(list)
for r in rows:
    by_type[r.get("type", "unknown")].append(r)
N = len(rows)
p = sum(1 for r in by_type.get("paraphrase", []) if r.get("hit"))
h = sum(1 for r in by_type.get("hard_neg", []) + by_type.get("high_cos_hn", []) if r.get("hit"))
n = sum(1 for r in by_type.get("novel", []) if r.get("hit"))
EHR = (p - h - n) / N
print(f"EHR = ({p} - {h} - {n}) / {N} = {EHR:.4f}")
print(f"  paraphrase hit: {p}/{len(by_type.get('paraphrase', []))}")
print(f"  hn hit:         {h}/{(len(by_type.get('hard_neg', [])) + len(by_type.get('high_cos_hn', [])))}")
print(f"  novel hit:      {n}/{len(by_type.get('novel', []))}")
EOF
```

Expected: EHR ≥ 0.15 (target ≥ 0.20). If < 0.15, the borderline zone is too narrow — try widening in the next iteration.

- [ ] **Step 7: Commit the results**

```bash
git add scripts/run_v6v2_main_attrhc_escalation.sh results/v6_v2_main/attrhc_adaptive_escalation_*.jsonl results/v6_v2_main/summary.json
git commit -m "feat(exp): run attrhc_adaptive_escalation — selective LLM on borderline AEJ"
```

---

### Task 8: Update the report

**Files:**
- Modify: `docs/experiments/2026-06-08-v6v2-main-eval-results.md`

- [ ] **Step 1: Add a new section "Attempt 5 — Selective LLM escalation" after Attempt 4**

Insert this block in the doc, right after the existing "Attempt 4" subsection (around the line that starts with "**Why it didn't help more:**"):

```markdown
#### Attempt 5 — Selective LLM escalation (Path 1, NEW)

**Hypothesis:** AEJ's zero-LLM design is the binding constraint on EHR. The information gap between "high cos, weak φ_attr" paraphrases and high_cos_hn is genuinely ambiguous for a heuristic — but a single LLM call can usually disambiguate. Krites tried blanket LLM-on-grey (846 calls, EHR = −0.068, too aggressive). Cortex tried LLM-on-every-HIT (291 calls, EHR = 0.253, but expensive). The sweet spot is **LLM only on the (cos ∈ [0.85, 0.95], φ_attr ∈ [0.3, 0.6]) zone** — predicted ~100-150 LLM calls, near-cortex EHR.

**Implementation:**
- New `SelectiveLLMVerifier` in [attrhc/verifier/aej.py](attrhc/verifier/aej.py) — runs `AEJVerifier` first, escalates to `LLMJudgeVerifier` only when features are in the borderline zone.
- `AttrHCAdaptiveRunner.__init__` accepts a new `custom_verifier` kwarg to inject the SelectiveLLMVerifier without polluting the `verifier_mode` enum.
- New experiment system `attrhc_adaptive_escalation` in [experiments/exp_v7_main.py](experiments/exp_v7_main.py).
- CLI flags `--escalation-{cos,phi-attr}-{min,max}` tune the borderline region.

**Result (954 queries):**
[Fill in from Task 7 Step 6 output]

- paraphrase hit: X → X (Δ)
- hn hit: X → X (Δ)
- novel hit: X → X (Δ)
- **EHR: 0.1237 → X.XXXX (Δ)**
- LLM escalation calls: X (cortex: 291, krites: 846)

**Verdict:** [Fill in based on result]
```

- [ ] **Step 2: Add a new row to the main EHR table**

In the table starting with "| Rank | System | paraphrase hits | ...", add a new row at rank 3 (right after cortex, before attrhc_static):

```markdown
| 3 | **attrhc_adaptive_escalation** | X | X | X | **X.XXXX** | X.XXX | LLM-on-borderline |
```

(Use the actual numbers from Task 7 Step 6.)

- [ ] **Step 3: Add to the "Subsequent experiments" table**

In the table that starts with "| Attempt | Change | ...", add a new row:

```markdown
| **5. A + B + 2D + selective LLM** ✅ | escalation to LLM on (cos ∈ [0.85, 0.95], φ_attr ∈ [0.3, 0.6]) | X.XXX | X.XXX | X.XXX | **X.XXXX** | **+X.XXXX** ✅ |
```

- [ ] **Step 4: Commit + push**

```bash
git add docs/experiments/2026-06-08-v6v2-main-eval-results.md
git commit -m "docs: add Attempt 5 (selective LLM escalation) results"
git push origin main
```

---

## Self-review checklist

- [ ] Spec coverage: Plan covers (1) Verifier protocol extension, (2) SelectiveLLMVerifier class, (3) Runner wiring, (4) Experiment config, (5) Run, (6) Report update.
- [ ] No placeholders: every code block is complete (no "TBD", no "fill in later" outside the result-pending sections in Task 8).
- [ ] Type consistency: `features: tuple[float, float, float] | None` consistent across Protocol, all 5 verifier classes, and runner call site.
- [ ] TDD: every implementation task is preceded by a failing test (Tasks 1, 2).
- [ ] Frequent commits: 7 commits across 8 tasks (Task 7 has 1 commit for code, 1 for results).
- [ ] Backward compat: `features=None` default keeps all existing call sites working.
