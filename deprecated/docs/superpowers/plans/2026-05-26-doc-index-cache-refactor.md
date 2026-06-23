# Doc-Index Cache Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the answer-reuse cache design (ANSWER_ALL / ANSWER_HINT) with a pure document-index cache: on a hit the pipeline skips retrieval and uses the cached document IDs, but always generates a fresh LLM answer.

**Architecture:** `CacheMode` is reduced to two values: `ENABLED` (use cached evidence_ids to skip retrieval) and `DISABLED` (pure RAG baseline). The `run()` method no longer has an early-return path that emits a cached answer directly — every query goes through LLM generation. The cache stores the mapping (query sub-goals → retrieved doc IDs), which is the reusable artefact; the answer is not the reusable artefact. Two additional fixes are bundled: TIME matching now uses Jaccard interval overlap (not cosine of a 6-dim encoded vector) and NUMERIC matching uses proximity 1/(1+|Δ|) (not cosine), making the main `lookup()` consistent with `soft_lookup()` / `compute_phi()`.

**Tech Stack:** Python 3.10+, NumPy, pytest

---

## File map

| File | Change |
|------|--------|
| `attrhc/rag/prompts.py` | Remove `{memory_section}` from template; remove `MEMORY_HEADER`, `CACHED_HEADER` |
| `attrhc/rag/pipeline.py` | Rewrite `CacheMode`; remove `use_answer_all` branch; simplify `run()`; clean imports |
| `attrhc/cache/attrhc.py` | Fix `_covers_subgoal()` TIME/NUMERIC branches; add `_match_time()`, `_match_numeric()` |
| `experiments/exp_cache_modes.py` | Drop ANSWER_ALL / ANSWER_HINT configs; rename DOC_INDEX configs to ENABLED |
| `tests/test_doc_index_cache.py` | New — unit tests for all four changes |

---

### Task 1: Simplify prompts and CacheMode enum

**Files:**
- Modify: `attrhc/rag/prompts.py:1-19`
- Modify: `attrhc/rag/pipeline.py:49-69`
- Modify: `attrhc/rag/pipeline.py:171`
- Test: `tests/test_doc_index_cache.py` (new)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_doc_index_cache.py`:

```python
"""Tests for doc-index cache refactor."""
import pytest
from attrhc.rag.pipeline import CacheMode


def test_cache_mode_has_enabled_and_disabled():
    assert CacheMode.ENABLED == "enabled"
    assert CacheMode.DISABLED == "disabled"


def test_cache_mode_no_answer_modes():
    names = {m.name for m in CacheMode}
    assert "ANSWER_ALL" not in names
    assert "ANSWER_HINT" not in names
    assert "DOC_INDEX" not in names


def test_prompt_template_no_memory_section():
    from attrhc.rag.prompts import GEN_USER_TMPL
    assert "{memory_section}" not in GEN_USER_TMPL


def test_prompt_renders_without_memory_section():
    from attrhc.rag.prompts import GEN_USER_TMPL
    rendered = GEN_USER_TMPL.format(query="What year?", evidence="[0] doc text")
    assert "What year?" in rendered
    assert "[0] doc text" in rendered
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /root/AttrHC && python -m pytest tests/test_doc_index_cache.py::test_cache_mode_has_enabled_and_disabled tests/test_doc_index_cache.py::test_cache_mode_no_answer_modes tests/test_doc_index_cache.py::test_prompt_template_no_memory_section -v 2>&1 | tail -20
```

Expected: FAIL — `CacheMode` has no `ENABLED` attribute; template still has `{memory_section}`.

- [ ] **Step 3: Rewrite `prompts.py`**

Replace the entire file:

```python
"""Prompts for the RAG generation step."""

GEN_SYSTEM = """Answer the question directly and concisely. Give the exact answer without preamble.
If the evidence doesn't contain the answer, say "I don't know" or give the closest relevant information.
Never start with "Based on the provided evidence" or similar phrases."""

GEN_USER_TMPL = """Question: {query}

Evidence:
{evidence}

Your Answer:"""
```

- [ ] **Step 4: Rewrite `CacheMode` in `pipeline.py` (lines 51-69)**

Replace the `CacheMode` class:

```python
class CacheMode(str, Enum):
    """Controls how historical cache is used during generation.

    ENABLED  — use cached evidence_ids to skip retrieval on hit; always
               generates a fresh LLM answer from those documents. Falls back
               to full retrieval when no suitable entries are found.
    DISABLED — pure RAG baseline; cache is never consulted for generation.
               (Cache write-back still runs if write_back=True.)
    """
    ENABLED  = "enabled"
    DISABLED = "disabled"
```

- [ ] **Step 5: Update default parameter in `__init__` (pipeline.py line 171)**

Change:
```python
        cache_mode: CacheMode = CacheMode.ANSWER_ALL,
```
To:
```python
        cache_mode: CacheMode = CacheMode.ENABLED,
```

- [ ] **Step 6: Update import in `pipeline.py` (line 49)**

Change:
```python
from .prompts import GEN_SYSTEM, GEN_USER_TMPL, MEMORY_HEADER, CACHED_HEADER
```
To:
```python
from .prompts import GEN_SYSTEM, GEN_USER_TMPL
```

- [ ] **Step 7: Run tests to verify they pass**

```bash
cd /root/AttrHC && python -m pytest tests/test_doc_index_cache.py::test_cache_mode_has_enabled_and_disabled tests/test_doc_index_cache.py::test_cache_mode_no_answer_modes tests/test_doc_index_cache.py::test_prompt_template_no_memory_section tests/test_doc_index_cache.py::test_prompt_renders_without_memory_section -v 2>&1 | tail -20
```

Expected: 4 PASSED

- [ ] **Step 8: Commit**

```bash
cd /root/AttrHC && git add attrhc/rag/prompts.py attrhc/rag/pipeline.py tests/test_doc_index_cache.py
git commit -m "refactor: reduce CacheMode to ENABLED/DISABLED, remove answer-hint prompt"
```

---

### Task 2: Refactor `run()` — remove answer-reuse paths

**Files:**
- Modify: `attrhc/rag/pipeline.py:250-510`
- Test: `tests/test_doc_index_cache.py`

Background: `run()` currently has two paths based on `use_answer_all`. The `if use_answer_all:` block (lines 321-346) returns a cached answer directly without LLM generation. The `else:` block (lines 347-508) handles all other cases. We delete the `if use_answer_all:` block entirely, promote the `else:` body to be unconditional, and unify the state suffix for doc-index hits.

- [ ] **Step 1: Add tests for run() routing**

Append to `tests/test_doc_index_cache.py`:

```python
import numpy as np
from unittest.mock import MagicMock, patch
from attrhc.cache.attrhc import LookupResult, LookupState
from attrhc.decompose.schema import Decomposition, SemanticSubGoal
from attrhc.rag.pipeline import AttrHCPipeline, CacheMode


def _make_pipeline(cache_mode: CacheMode) -> AttrHCPipeline:
    """Minimal pipeline with all dependencies mocked."""
    decomposer = MagicMock()
    decomp = Decomposition(
        sub_goals=[SemanticSubGoal(description="test", confidence=1.0)],
        raw_query="test query",
    )
    decomposer.return_value = decomp
    decomposer._last_usage = {}

    cache = MagicMock()
    cache.soft_lookup.return_value = []

    retriever = MagicMock()
    retriever.retrieve_for_subgoals.return_value = []
    retriever.db = MagicMock()
    retriever.db.get.return_value = None

    gen_llm = MagicMock()
    resp = MagicMock()
    resp.text = "generated answer"
    resp.usage = {}
    gen_llm.generate.return_value = resp

    evaluator = MagicMock()
    eval_report = MagicMock()
    eval_report.asr.asr = 0.8
    eval_report.asr.hcvr = 0.0
    eval_report.asr.overall = 0.8
    eval_report.asr.per_goal = []
    evaluator.evaluate.return_value = eval_report
    evaluator._last_usage = {}

    text_encoder = MagicMock()
    text_encoder.encode.return_value = [np.zeros(128, dtype=np.float32)]

    pipeline = AttrHCPipeline(
        decomposer=decomposer,
        cache=cache,
        retriever=retriever,
        gen_llm=gen_llm,
        evaluator=evaluator,
        text_encoder=text_encoder,
        cache_mode=cache_mode,
        write_back=False,
        soft_top_k=0,
    )
    return pipeline


def test_enabled_all_hit_still_calls_llm():
    """Cache ALL hit with ENABLED must call LLM — never return cached answer directly."""
    pipeline = _make_pipeline(CacheMode.ENABLED)
    entry = MagicMock()
    entry.entry_id = "e1"
    entry.evidence_ids = ["doc1", "doc2"]
    entry.confidence = 0.9
    all_hit = LookupResult(
        state=LookupState.ALL,
        chosen_entries=[entry],
        covered_goal_idx={0},
        residual_goals=[],
        evidence_ids=["doc1", "doc2"],
        answer="cached old answer",
    )
    pipeline.cache.lookup.return_value = all_hit
    doc = MagicMock()
    doc.doc_id = "doc1"
    doc.text = "some doc text"
    pipeline.retriever.db.get.return_value = doc

    result = pipeline.run("test query")

    assert result.answer == "generated answer"
    pipeline.gen_llm.generate.assert_called_once()
    assert result.state == "cache_all"


def test_disabled_never_calls_cache_lookup():
    """DISABLED mode must skip cache.lookup() entirely."""
    pipeline = _make_pipeline(CacheMode.DISABLED)
    result = pipeline.run("test query")
    pipeline.cache.lookup.assert_not_called()
    assert result.state == "cache_none"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /root/AttrHC && python -m pytest tests/test_doc_index_cache.py::test_enabled_all_hit_still_calls_llm tests/test_doc_index_cache.py::test_disabled_never_calls_cache_lookup -v 2>&1 | tail -30
```

Expected: `test_enabled_all_hit_still_calls_llm` FAILS because `run()` still returns the cached answer directly; `test_disabled_never_calls_cache_lookup` may pass or fail depending on current DISABLED logic.

- [ ] **Step 3: Remove `use_answer_all` block and fix `run()`**

In `attrhc/rag/pipeline.py`, make three targeted edits:

**Edit A — delete the `use_answer_all` block and `else:` (lines ~321–348).**

Find and delete this entire section (from the comment to the `else:` line):

```python
        # ── ANSWER_ALL: strict full-hit → return cached answer immediately ──────
        use_answer_all = (
            self.cache_mode == CacheMode.ANSWER_ALL
            and lookup.state == LookupState.ALL
            and lookup.answer
        )
        if use_answer_all:
            answer = lookup.answer
            state = "cache_all"
            evidence_ids = lookup.evidence_ids
            evidence_snips: list[str] = []
            high_conf = all(e.confidence >= 0.7 for e in lookup.chosen_entries)
            if high_conf and lookup.chosen_entries:
                avg_conf = sum(e.confidence for e in lookup.chosen_entries) / len(lookup.chosen_entries)
                asr = avg_conf
                hcvr = 0.0
                overall = avg_conf
                per_goal = []
            else:
                report = self.evaluator.evaluate(query, decomp, answer, evidence_snippets=evidence_snips)
                self._add_usage("eval", self.evaluator._last_usage)
                asr = report.asr.asr
                hcvr = report.asr.hcvr
                overall = report.asr.overall
                per_goal = report.asr.per_goal

        # ── All other modes: retrieve + generate ─────────────────────────────────
        else:
```

Replace the entire block above with just the comment:

```python
        # ── Retrieve + generate (always; cache supplies doc IDs, not answers) ────
```

Then dedent the body that was inside `else:` by one level (remove 4 spaces of indentation from lines ~349–508). The body starts with:
```python
            # Encode query vector once; reused by soft_lookup and skyline retrieval.
            query_emb = ...
```
and ends just before `for e in lookup.chosen_entries:`.

**Edit B — change `CacheMode.DOC_INDEX` to `CacheMode.ENABLED` and fix `state_suffix` (~line 367).**

Find:
```python
            if self.cache_mode == CacheMode.DOC_INDEX and (
                lookup.chosen_entries or soft_hits
            ):
```
Replace with:
```python
            if self.cache_mode == CacheMode.ENABLED and (
                lookup.chosen_entries or soft_hits
            ):
```

Inside that block, find:
```python
                state_suffix = "cache_doc"
```
Replace with:
```python
                state_suffix = (
                    "cache_all" if lookup.state == LookupState.ALL else "cache_partial"
                )
```

**Edit C — replace `memory_section` block (~lines 429–441).**

Find:
```python
            # ── Build memory_section for ANSWER_HINT (no-op for DOC_INDEX/DISABLED)
            memory_parts: list[str] = []
            if self.cache_mode == CacheMode.ANSWER_HINT:
                if lookup.chosen_entries:
                    strict_block = "\n".join(
                        f"Q: {e.query}\nA: {e.answer}" for e in lookup.chosen_entries
                    )
                    memory_parts.append(f"{CACHED_HEADER}\n{strict_block}")
                if soft_hits:
                    soft_block = "\n".join(
                        f"Q: {e.query}\nA: {e.answer}" for e, _ in soft_hits
                    )
                    memory_parts.append(f"{MEMORY_HEADER}\n{soft_block}")
            memory_section = ("\n\n".join(memory_parts) + "\n\n") if memory_parts else ""
```
Replace with:
```python
            memory_section = ""
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /root/AttrHC && python -m pytest tests/test_doc_index_cache.py::test_enabled_all_hit_still_calls_llm tests/test_doc_index_cache.py::test_disabled_never_calls_cache_lookup -v 2>&1 | tail -20
```

Expected: 2 PASSED

- [ ] **Step 5: Run existing pipeline tests to catch regressions**

```bash
cd /root/AttrHC && python -m pytest tests/ -v --tb=short 2>&1 | tail -40
```

Expected: existing tests pass (none depend on ANSWER_ALL behaviour directly).

- [ ] **Step 6: Commit**

```bash
cd /root/AttrHC && git add attrhc/rag/pipeline.py tests/test_doc_index_cache.py
git commit -m "refactor: run() always generates fresh answer; cache supplies doc IDs only"
```

---

### Task 3: Fix TIME and NUMERIC metrics in `_covers_subgoal()`

**Files:**
- Modify: `attrhc/cache/attrhc.py:525-610`
- Test: `tests/test_doc_index_cache.py`

Background: `_covers_subgoal()` for `TimeSubGoal` calls `_match_vec()` which computes `cosine(TimeEncoder_6dim_vec, goal_vec) >= 0.85`. This is geometrically meaningless for interval overlap. The correct metric is Jaccard interval overlap, which `compute_phi()` already uses in `soft_lookup()`. The same mismatch exists for `NumericSubGoal` (should be `1/(1+|Δ|)`). The fix replaces these two branches with `_match_time()` and `_match_numeric()` helper methods.

The bucket `AttrPayload.value` for TIME entries is set in `pipeline._write_back()` as:
```python
AttrPayload(value=(g.start, g.end), embedding=emb, raw_text=f"{g.start}..{g.end}")
```
So `p.value` is a `(start_iso, end_iso)` tuple.

For NUMERIC entries:
```python
AttrPayload(value=g.value, embedding=emb, raw_text=f"{g.value} {g.unit or ''}".strip())
```
So `p.value` is the raw numeric value (float or int).

The helper `_parse_iso_to_ts()` and `_jaccard_interval()` already exist in `attrhc/cache/skyline/typed_skyline.py` and are imported by `SkylineRetriever`.

- [ ] **Step 1: Add tests for TIME and NUMERIC matching**

Append to `tests/test_doc_index_cache.py`:

```python
import time as _time
from attrhc.cache.attrhc import AttrHC
from attrhc.cache.entry import AttrPayload, AttributeBucket, CacheEntry
from attrhc.decompose.schema import AttrType, TimeSubGoal, NumericSubGoal


def _make_time_entry(start_iso: str, end_iso: str) -> CacheEntry:
    """CacheEntry with one TIME bucket payload using ISO string tuple values."""
    from attrhc.encoders.time_encoder import TimeEncoder
    enc = TimeEncoder()
    emb = enc.encode(start_iso, end_iso)
    entry = CacheEntry(
        query="dummy",
        answer="",
        query_embedding=np.zeros(128, dtype=np.float32),
    )
    payload = AttrPayload(value=(start_iso, end_iso), embedding=emb, raw_text=f"{start_iso}..{end_iso}")
    entry.add_attribute(AttrType.TIME, payload)
    return entry


def _make_numeric_entry(val: float) -> CacheEntry:
    """CacheEntry with one NUMERIC bucket payload."""
    from attrhc.encoders.numeric_encoder import NumericEncoder
    enc = NumericEncoder()
    emb = enc.encode(val, "")
    entry = CacheEntry(
        query="dummy",
        answer="",
        query_embedding=np.zeros(128, dtype=np.float32),
    )
    payload = AttrPayload(value=val, embedding=emb, raw_text=str(val))
    entry.add_attribute(AttrType.NUMERIC, payload)
    return entry


def test_time_matching_overlapping_intervals():
    """Goal interval fully within cached interval → Jaccard = 6/10 = 0.6 ≥ 0.5."""
    cache = AttrHC()
    entry = _make_time_entry("2010-01-01", "2020-12-31")
    goal = TimeSubGoal(start="2012-01-01", end="2018-12-31", confidence=1.0)
    result = cache._covers_subgoal(entry, goal, None)
    assert result is True


def test_time_matching_non_overlapping_intervals():
    """Non-overlapping time intervals should not match."""
    cache = AttrHC()
    entry = _make_time_entry("1990-01-01", "1999-12-31")
    goal = TimeSubGoal(start="2010-01-01", end="2020-12-31", confidence=1.0)
    result = cache._covers_subgoal(entry, goal, None)
    assert result is False, "non-overlapping intervals should not match"


def test_numeric_matching_close_values():
    """Values within proximity threshold should match (1/(1+|Δ|) >= 0.5 → |Δ| <= 1)."""
    cache = AttrHC()
    entry = _make_numeric_entry(42.0)
    goal = NumericSubGoal(value=42.5, unit="", confidence=1.0)
    result = cache._covers_subgoal(entry, goal, None)
    assert result is True, "|Δ|=0.5 → proximity=0.67 ≥ 0.5"


def test_numeric_matching_far_values():
    """Values far apart should not match."""
    cache = AttrHC()
    entry = _make_numeric_entry(42.0)
    goal = NumericSubGoal(value=100.0, unit="", confidence=1.0)
    result = cache._covers_subgoal(entry, goal, None)
    assert result is False, "|Δ|=58 → proximity≈0.017 < 0.5"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /root/AttrHC && python -m pytest tests/test_doc_index_cache.py::test_time_matching_overlapping_intervals tests/test_doc_index_cache.py::test_time_matching_non_overlapping_intervals tests/test_doc_index_cache.py::test_numeric_matching_close_values tests/test_doc_index_cache.py::test_numeric_matching_far_values -v 2>&1 | tail -30
```

Expected: tests may pass or fail inconsistently due to cosine metric on encoded vectors.

- [ ] **Step 3: Add `_match_time()` and `_match_numeric()` to `attrhc/cache/attrhc.py`**

In `attrhc/cache/attrhc.py`, append these two static methods after `_cosine_any()` (around line 601):

```python
    @staticmethod
    def _match_time(bucket: "AttributeBucket", goal: "TimeSubGoal") -> bool:
        """Jaccard interval overlap between cache payload and goal time range.

        Threshold 0.5: at least half of the union must be shared.
        """
        from .skyline.typed_skyline import _jaccard_interval, _parse_iso_to_ts
        t0 = _parse_iso_to_ts(goal.start)
        t1 = _parse_iso_to_ts(goal.end)
        if t0 is None and t1 is None:
            return False
        if t0 is None:
            t0 = t1
        if t1 is None:
            t1 = t0
        for p in bucket.payloads:
            if not isinstance(p.value, (tuple, list)) or len(p.value) < 2:
                continue
            ps = _parse_iso_to_ts(str(p.value[0]))
            pe = _parse_iso_to_ts(str(p.value[1]))
            if ps is None:
                ps = pe
            if pe is None:
                pe = ps
            if ps is None:
                continue
            if _jaccard_interval(float(ps), float(pe), float(t0), float(t1)) >= 0.5:
                return True
        return False

    @staticmethod
    def _match_numeric(bucket: "AttributeBucket", goal: "NumericSubGoal") -> bool:
        """Proximity 1/(1+|Δ|) between cache payload value and goal value.

        Threshold 0.5: equivalent to |Δ| <= 1.0 in native units.
        """
        try:
            goal_val = float(goal.value)
        except (TypeError, ValueError):
            return False
        for p in bucket.payloads:
            try:
                entry_val = float(p.value)
            except (TypeError, ValueError):
                continue
            if 1.0 / (1.0 + abs(goal_val - entry_val)) >= 0.5:
                return True
        return False
```

- [ ] **Step 4: Wire `_match_time()` and `_match_numeric()` into `_covers_subgoal()`**

In `attrhc/cache/attrhc.py`, find the TIME and NUMERIC branches in `_covers_subgoal()` (lines ~552-554):

```python
        if isinstance(goal, TimeSubGoal):
            return self._match_vec(bucket, goal_emb, threshold=0.85)
        if isinstance(goal, NumericSubGoal):
            return self._match_vec(bucket, goal_emb, threshold=0.85)
```

Replace with:

```python
        if isinstance(goal, TimeSubGoal):
            return self._match_time(bucket, goal)
        if isinstance(goal, NumericSubGoal):
            return self._match_numeric(bucket, goal)
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
cd /root/AttrHC && python -m pytest tests/test_doc_index_cache.py -v 2>&1 | tail -30
```

Expected: all tests in the file pass.

- [ ] **Step 6: Run full test suite**

```bash
cd /root/AttrHC && python -m pytest tests/ -v --tb=short 2>&1 | tail -40
```

Expected: no regressions.

- [ ] **Step 7: Commit**

```bash
cd /root/AttrHC && git add attrhc/cache/attrhc.py tests/test_doc_index_cache.py
git commit -m "fix: use Jaccard/proximity for TIME/NUMERIC in _covers_subgoal"
```

---

### Task 4: Simplify `exp_cache_modes.py` configs

**Files:**
- Modify: `experiments/exp_cache_modes.py:1-60`
- Test: `tests/test_doc_index_cache.py`

- [ ] **Step 1: Add import validation test**

Append to `tests/test_doc_index_cache.py`:

```python
def test_exp_cache_modes_configs_are_valid():
    """All CONFIGS in exp_cache_modes use valid CacheMode values."""
    from experiments.exp_cache_modes import CONFIGS
    from attrhc.rag.pipeline import CacheMode
    valid_modes = {m.value for m in CacheMode}
    for cfg in CONFIGS:
        assert cfg["cache_mode"].value in valid_modes, (
            f"Config {cfg['name']!r} uses invalid mode {cfg['cache_mode']!r}"
        )
    names = [cfg["name"] for cfg in CONFIGS]
    assert "rag_base" in names
    assert len(CONFIGS) == 3, f"Expected 3 configs, got {len(CONFIGS)}: {names}"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd /root/AttrHC && python -m pytest tests/test_doc_index_cache.py::test_exp_cache_modes_configs_are_valid -v 2>&1 | tail -20
```

Expected: FAIL — CONFIGS still contains `ANSWER_ALL`/`ANSWER_HINT` references and has 6 entries.

- [ ] **Step 3: Update `CONFIGS` in `experiments/exp_cache_modes.py`**

Find the `CONFIGS` block (lines 53-60) and the module docstring, and replace:

```python
"""Experiment: Cache-mode ablation.

Compares six configurations that differ in how historical cache information is
used during retrieval and generation:

  rag_base           — DISABLED, no cache read  (pure RAG baseline)
  strict_answer_all  — ANSWER_ALL,  soft_top_k=0  (original default behaviour)
  strict_answer_hint — ANSWER_HINT, soft_top_k=0  (strict hits as LLM hints)
  strict_doc         — DOC_INDEX,   soft_top_k=0  (strict hits as doc pointer)
  soft_answer_hint   — ANSWER_HINT, soft_top_k=3  (strict + soft hits as hints)
  soft_doc           — DOC_INDEX,   soft_top_k=3  (strict + soft hits as doc ptr)

Each config is evaluated on the same test examples.  The cache is pre-populated
by directly injecting the warmup examples (no LLM cost, avoids cache read during
warmup).  Write-back is disabled during the test phase to keep cache states
comparable.
```

with:

```python
"""Experiment: Cache-mode ablation.

Compares three configurations:

  rag_base       — DISABLED, no cache read  (pure RAG baseline)
  strict_enabled — ENABLED, soft_top_k=0   (strict hits as doc pointer)
  soft_enabled   — ENABLED, soft_top_k=3   (strict + soft hits as doc pointer)

Cache is pre-populated via direct warmup injection; write-back disabled during
test phase to keep cache states comparable.
```

Also replace the `CONFIGS` list (lines 53-60):

```python
CONFIGS: list[dict] = [
    dict(name="rag_base",       cache_mode=CacheMode.DISABLED, soft_top_k=0, write_back=False),
    dict(name="strict_enabled", cache_mode=CacheMode.ENABLED,  soft_top_k=0, write_back=False),
    dict(name="soft_enabled",   cache_mode=CacheMode.ENABLED,  soft_top_k=3, write_back=False),
]
```

- [ ] **Step 4: Run test to verify it passes**

```bash
cd /root/AttrHC && python -m pytest tests/test_doc_index_cache.py::test_exp_cache_modes_configs_are_valid -v 2>&1 | tail -10
```

Expected: PASSED

- [ ] **Step 5: Run full test suite**

```bash
cd /root/AttrHC && python -m pytest tests/ -v --tb=short 2>&1 | tail -40
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

```bash
cd /root/AttrHC && git add experiments/exp_cache_modes.py tests/test_doc_index_cache.py
git commit -m "refactor: simplify exp_cache_modes to 3 configs (ENABLED / DISABLED)"
```
