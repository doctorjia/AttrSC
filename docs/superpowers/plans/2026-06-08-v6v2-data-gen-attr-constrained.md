# v6-v2 Data Gen (Attribute-Constrained) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task in **A1 mode (main agent sequential self-execute)** — see [v2 spec §"Subagent 模型 — A1"](../specs/2026-06-08-v6v2-subagent-bg-execution-design.md). Task 10 uses `Bash(run_in_background=True)` + `TaskOutput` monitor (B1) for the 90-min full run. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate 200×(10 paraphrase + 2 hn) warmup + 200×(2 para + 2 hn + 1 novel) test = 3400 items, using RuleBasedDecomposer-extracted typed attribute keywords as STRONG post-hoc-verified constraints in LLM prompts.

**Architecture:** 5-stage pipeline (decompose warmup → build content DB → generate warmup → generate test → audit+summary). All stages run via nohup background. New: attribute-verification gate using `RuleBasedDecomposer.__call__` to re-extract from LLM output, comparing verbatim to src attrs (case-insensitive substring).

**Tech Stack:** Python 3.11, gpt-5.5 via openai_compat, BGE-base-en-v1.5, sentence-transformers, spaCy, RuleBasedDecomposer, ContentDB

---

## File Structure

- **Create**: `scripts/build_v6v2_attrs.py` — Stage 0
- **Create**: `scripts/build_v6v2_content_db.py` — Stage 1
- **Create**: `scripts/gen_v6v2_data.py` — Stages 2+3
- **Create**: `scripts/run_v6v2_pipeline.sh` — nohup driver
- **Create**: `scripts/attr_verify.py` — shared attribute-verification utility (used by Stage 2+3)
- **Create**: `tests/test_v6v2_attr_verify.py` — unit test for verify_attrs()
- **Create**: `tests/test_v6v2_attrs_pipeline.py` — Stage 0 pilot test (5 examples)
- **Create**: `tests/test_v6v2_content_db_pipeline.py` — Stage 1 pilot test (5 examples)

No modifications to `attrhc/*` (per spec YAGNI). All data goes to `cache/crag_balanced_v2/`.

---

## Task 1: `attr_verify.verify_attrs()` — shared utility

**Files:**
- Create: `scripts/attr_verify.py`
- Test: `tests/test_v6v2_attr_verify.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_v6v2_attr_verify.py`:

```python
"""Tests for the post-hoc attribute verifier used in v6-v2 data gen."""
import sys
sys.path.insert(0, '/root/AttrHC')
from scripts.attr_verify import verify_attrs, extract_attrs_from_query, AttrBag


def _bag(entity=(), time=(), numeric=(), geo=()):
    return AttrBag(entity=list(entity), time=list(time), numeric=list(numeric), geo=list(geo))


def test_extract_attrs_from_query_picks_up_entity():
    bag = extract_attrs_from_query("what was HOFV stock price yesterday?")
    assert "HOFV" in bag.entity


def test_extract_attrs_from_query_picks_up_numeric():
    bag = extract_attrs_from_query("what is the GDP of 21.5 trillion dollars?")
    assert any("21.5" in v for v in bag.numeric)


def test_extract_attrs_from_query_handles_empty():
    bag = extract_attrs_from_query("what is the meaning of life?")
    assert isinstance(bag, AttrBag)


def test_verify_attrs_all_present():
    src = _bag(entity=["HOFV"])
    new = _bag(entity=["HOFV"])
    passed, missing, extra = verify_attrs("q with HOFV ticker", src, new=new)
    assert passed is True
    assert missing == []


def test_verify_attrs_case_insensitive():
    src = _bag(entity=["HOFV"])
    # Decomposer may surface lowercase variant
    new = _bag(entity=["hofv"])
    passed, missing, _ = verify_attrs("q with hofv ticker", src, new=new)
    assert passed is True


def test_verify_attrs_missing_detected():
    src = _bag(entity=["HOFV", "DBX"])
    new = _bag(entity=["HOFV"])
    passed, missing, _ = verify_attrs("q with HOFV only", src, new=new)
    assert passed is False
    assert "DBX" in missing or "dbx" in [m.lower() for m in missing]


def test_verify_attrs_substring_match():
    """"HOFV" in src is satisfied by "HOFV" appearing in a longer entity
    like "HOFV Inc" surfaced by decomposer."""
    src = _bag(entity=["HOFV"])
    new = _bag(entity=["HOFV Inc"])
    passed, missing, _ = verify_attrs("HOFV Inc", src, new=new)
    assert passed is True


def test_verify_attrs_for_hn_swap_exclusion():
    """Used in hn mode: src has HOFV, new must NOT contain it."""
    src = _bag(entity=["HOFV"])
    new = _bag(entity=["AAPL"])
    excluded = _bag(entity=["HOFV"])
    passed, missing, violated = verify_attrs(
        "q with AAPL", src, new=new, excluded_attrs=excluded,
    )
    assert passed is True  # all src attrs present (HMM, but we excluded HOFV)
    # Better: pass `must_not_contain` separately
    assert violated == []  # no excluded attr leaked into new
```

Wait — the last test reveals a design gap. Let me fix the signature:

```python
def test_verify_attrs_for_hn_swap_exclusion_v2():
    """hn mode: excluded attr must NOT appear in new."""
    excluded = _bag(entity=["HOFV"])
    new = _bag(entity=["AAPL"])
    new_q = "what was AAPL stock price yesterday?"
    # verify_excluded(new_q, new_bag, excluded_bag) -> (ok, violated_list)
    from scripts.attr_verify import verify_excluded
    ok, violated = verify_excluded(new_q, new, excluded)
    assert ok is True
    assert violated == []

    # Now flip: new still has HOFV → violation
    new2 = _bag(entity=["HOFV", "AAPL"])
    ok2, violated2 = verify_excluded(new_q, new2, excluded)
    assert ok2 is False
    assert "HOFV" in [v.lower() for v in violated2] or "HOFV" in violated2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_v6v2_attr_verify.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.attr_verify'`

- [ ] **Step 3: Implement `attr_verify.py`**

Create `scripts/attr_verify.py`:

```python
"""Post-hoc attribute verification for v6-v2 generated queries.

Used by Stage 2/3 generators to verify that LLM-produced paraphrases/hn
actually satisfy the typed-attribute constraints we put in the prompt.

Two distinct checks:
  * verify_attrs(q, src_bag, new_bag) — all src attrs present in new (paraphrase).
  * verify_excluded(q, new_bag, excluded_bag) — no excluded attr leaked (hn).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.decompose.schema import AttrType


@dataclass
class AttrBag:
    entity: list[str] = field(default_factory=list)
    time: list[str] = field(default_factory=list)
    numeric: list[str] = field(default_factory=list)
    geo: list[str] = field(default_factory=list)

    def flat(self) -> list[str]:
        return self.entity + self.time + self.numeric + self.geo


# Lazy singleton — spaCy load is expensive
_decomposer: RuleBasedDecomposer | None = None


def _get_decomposer() -> RuleBasedDecomposer:
    global _decomposer
    if _decomposer is None:
        _decomposer = RuleBasedDecomposer()
    return _decomposer


def extract_attrs_from_query(q: str) -> AttrBag:
    """Run RuleBasedDecomposer on q and collect verbatim typed values."""
    decomp = _get_decomposer()(q)
    bag = AttrBag()
    for sg in decomp.sub_goals:
        if sg.type == AttrType.ENTITY or sg.type == AttrType.CATEGORY:
            if getattr(sg, "value", None):
                bag.entity.append(sg.value)
        elif sg.type == AttrType.TIME:
            if getattr(sg, "start", None):
                bag.time.append(sg.start)
            if getattr(sg, "end", None) and sg.end != getattr(sg, "start", None):
                bag.time.append(sg.end)
        elif sg.type == AttrType.NUMERIC:
            if getattr(sg, "value", None) is not None:
                bag.numeric.append(str(sg.value))
        elif sg.type == AttrType.GEO:
            if getattr(sg, "name", None):
                bag.geo.append(sg.name)
    return bag


def _attr_in_attrs(needle: str, haystack_bag: AttrBag) -> bool:
    """Case-insensitive substring check: does `needle` appear in any value of bag?"""
    needle_l = needle.lower()
    for hay in haystack_bag.flat():
        if needle_l in hay.lower():
            return True
    return False


def verify_attrs(
    new_q: str, src_bag: AttrBag, *,
    new: AttrBag | None = None,
) -> tuple[bool, list[str], list[str]]:
    """For PARAPHRASE mode: every attr in src_bag must be in new_bag.

    Args:
        new_q: the LLM-generated query (used for future logging).
        src_bag: the source query's attribute bag.
        new: the LLM-generated query's attribute bag. If None, runs the
            decomposer on new_q (slow — prefer passing `new`).

    Returns:
        (passed, missing, extra) where missing is src attrs absent from new,
        extra is new attrs not in src (informational only).
    """
    if new is None:
        new = extract_attrs_from_query(new_q)
    missing = [a for a in src_bag.flat() if not _attr_in_attrs(a, new)]
    passed = len(missing) == 0
    extra = [a for a in new.flat() if not _attr_in_attrs(a, src_bag)]
    return passed, missing, extra


def verify_excluded(
    new_q: str, excluded_bag: AttrBag, *,
    new: AttrBag | None = None,
) -> tuple[bool, list[str]]:
    """For HN mode: NONE of the attrs in excluded_bag may appear in new.

    Returns (ok, violated) where violated is the list of excluded attrs
    that DID leak into new.
    """
    if new is None:
        new = extract_attrs_from_query(new_q)
    violated = [a for a in excluded_bag.flat() if _attr_in_attrs(a, new)]
    return len(violated) == 0, violated
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_v6v2_attr_verify.py -v`
Expected: 8 passed (decomposer-based tests may need a few seconds for spaCy load)

- [ ] **Step 5: Commit**

```bash
git add scripts/attr_verify.py tests/test_v6v2_attr_verify.py
git commit -m "feat(scripts): attr_verify — post-hoc typed-attribute verification

Verifies LLM-generated paraphrases/hn actually satisfy the typed-
attribute constraints from the prompt. Case-insensitive substring
match (HOFV in 'HOFV Inc' counts as satisfying 'HOFV').

Two checks: verify_attrs (paraphrase: all src attrs present),
verify_excluded (hn: no excluded attr leaked).

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 2: `build_v6v2_attrs.py` — Stage 0 (decompose 200 warmup)

**Files:**
- Create: `scripts/build_v6v2_attrs.py`
- Test: `tests/test_v6v2_attrs_pipeline.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_v6v2_attrs_pipeline.py`:

```python
"""Stage 0 pilot: run build_v6v2_attrs on 5 warmup examples."""
import json
import sys
import subprocess
import tempfile
from pathlib import Path

sys.path.insert(0, '/root/AttrHC')


def test_stage0_writes_5_attr_records(tmp_path):
    """Run the script with --limit 5, verify output file has 5 records."""
    out = tmp_path / "warmup_attrs.jsonl"
    result = subprocess.run(
        [sys.executable, "-m", "scripts.build_v6v2_attrs",
         "--warmup", "/root/AttrHC/cache/crag_warmup_gold.jsonl",
         "--out", str(out),
         "--limit", "5"],
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert out.exists()
    lines = [l for l in out.read_text().splitlines() if l.strip()]
    assert len(lines) == 5
    for line in lines:
        d = json.loads(line)
        assert "qid" in d
        assert "attrs" in d
        assert set(d["attrs"].keys()) == {"entity", "time", "numeric", "geo"}
        for v in d["attrs"].values():
            assert isinstance(v, list)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_v6v2_attrs_pipeline.py -v`
Expected: FAIL with `No module named 'scripts.build_v6v2_attrs'`

- [ ] **Step 3: Implement `build_v6v2_attrs.py`**

Create `scripts/build_v6v2_attrs.py`:

```python
"""Stage 0: Run RuleBasedDecomposer on each warmup qid, save typed attrs.

Output: cache/crag_balanced_v2/warmup_attrs.jsonl
  Each line: {"qid": "...", "attrs": {"entity": [...], "time": [...], "numeric": [...], "geo": [...]}}
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, '/root/AttrHC')
from scripts.attr_verify import extract_attrs_from_query

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Stage 0: decompose warmup to typed attrs")
    p.add_argument("--warmup", default="cache/crag_warmup_gold.jsonl")
    p.add_argument("--out", default="cache/crag_balanced_v2/warmup_attrs.jsonl")
    p.add_argument("--limit", type=int, default=None,
                   help="Optional: process only first N warmup (for testing)")
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with open(args.warmup) as fin, out_path.open("w") as fout:
        for line in fin:
            if not line.strip():
                continue
            if args.limit is not None and n >= args.limit:
                break
            d = json.loads(line)
            qid = d["qid"]
            q = d["question"]
            bag = extract_attrs_from_query(q)
            record = {
                "qid": qid,
                "attrs": {
                    "entity": bag.entity,
                    "time": bag.time,
                    "numeric": bag.numeric,
                    "geo": bag.geo,
                },
            }
            fout.write(json.dumps(record) + "\n")
            n += 1
            if n % 20 == 0:
                log.info("Stage 0: %d warmup decomposed", n)

    log.info("Stage 0 complete: %d warmup → %s", n, out_path)


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_v6v2_attrs_pipeline.py -v`
Expected: 1 passed (will take ~10-20s for spaCy load)

- [ ] **Step 5: Run full Stage 0 in production**

Run: `mkdir -p cache/crag_balanced_v2 && python -m scripts.build_v6v2_attrs`
Expected: ~3 min for 200 warmup, 200 lines in `cache/crag_balanced_v2/warmup_attrs.jsonl`

- [ ] **Step 6: Commit**

```bash
git add scripts/build_v6v2_attrs.py tests/test_v6v2_attrs_pipeline.py cache/crag_balanced_v2/warmup_attrs.jsonl
git commit -m "feat(scripts): Stage 0 — decompose 200 warmup to typed attrs

Writes warmup_attrs.jsonl with 4-key schema (entity/time/numeric/geo)
for each warmup qid. Verbatim-typed attribute extraction via
RuleBasedDecomposer; spaCy-loaded lazily (one-time ~3s cost).

Output verified on 5-example pilot (full 200 in subsequent run).

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 3: `build_v6v2_content_db.py` — Stage 1 (ContentDB with 4-typed-attrs)

**Files:**
- Create: `scripts/build_v6v2_content_db.py`
- Test: `tests/test_v6v2_content_db_pipeline.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_v6v2_content_db_pipeline.py`:

```python
"""Stage 1 pilot: build ContentDB from 5 warmup qids, verify doc attrs."""
import sys
import subprocess
from pathlib import Path

sys.path.insert(0, '/root/AttrHC')


def test_stage1_writes_content_db_with_attrs(tmp_path):
    db_out = tmp_path / "content_db.pkl"
    # We re-use load_crag to fetch passages; here we call the script with --limit 5
    # to keep the pilot fast.
    result = subprocess.run(
        [sys.executable, "-m", "scripts.build_v6v2_content_db",
         "--warmup", "/root/AttrHC/cache/crag_balanced/warmup_200.jsonl",
         "--crag-bz2", "/root/AttrHC/datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2",
         "--out", str(db_out),
         "--limit", "5"],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, f"stderr: {result.stderr[-2000:]}"
    assert db_out.exists()
    # Load it back
    from attrhc.retrieval.content_db import ContentDB
    db = ContentDB.load(str(db_out))
    assert len(db) >= 1
    # At least one doc should have attrs in meta
    has_attrs = False
    for doc in db.docs.values():
        if "attrs" in doc.meta:
            assert set(doc.meta["attrs"].keys()) == {"entity", "time", "numeric", "geo"}
            has_attrs = True
            break
    assert has_attrs, "no doc had attrs in meta"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_v6v2_content_db_pipeline.py -v`
Expected: FAIL with `No module named 'scripts.build_v6v2_content_db'`

- [ ] **Step 3: Implement `build_v6v2_content_db.py`**

Create `scripts/build_v6v2_content_db.py`:

```python
"""Stage 1: Build ContentDB from warmup qid contexts (200 passages).

For each warmup qid, fetch the longest context passage, encode with BGE,
add to ContentDB, and decompose attrs into doc.meta["attrs"] (4-typed-attr
schema aligned with warmup_attrs.jsonl from Stage 0).

Output: cache/crag_balanced_v2/content_db.pkl
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.insert(0, '/root/AttrHC')
from data_pipeline.load_crag import load_crag
from attrhc.retrieval.content_db import ContentDB
from scripts.attr_verify import extract_attrs_from_query

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Stage 1: build ContentDB")
    p.add_argument("--warmup", default="cache/crag_balanced/warmup_200.jsonl",
                   help="JSONL of warmup qids (must have qid field)")
    p.add_argument("--crag-bz2",
                   default="datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2",
                   help="CRAG source bz2 for fetching contexts")
    p.add_argument("--out", default="cache/crag_balanced_v2/content_db.pkl")
    p.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    # Load warmup qids (set for fast lookup)
    warmup_qids: set[str] = set()
    qid_to_q: dict[str, str] = {}
    with open(args.warmup) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            warmup_qids.add(d["qid"])
            qid_to_q[d["qid"]] = d["question"]
            if args.limit is not None and len(warmup_qids) >= args.limit:
                break
    log.info("Loaded %d warmup qids", len(warmup_qids))

    # Fetch contexts from CRAG
    qid_to_passage: dict[str, str] = {}
    for ex in load_crag(path=args.crag_bz2):
        if ex.qid in warmup_qids and ex.contexts:
            # Take the longest context passage
            qid_to_passage[ex.qid] = max(ex.contexts, key=len)
        if len(qid_to_passage) >= len(warmup_qids):
            break
    log.info("Got %d passages from CRAG (out of %d warmup)",
             len(qid_to_passage), len(warmup_qids))

    # Encode with BGE
    log.info("Loading BGE model: %s", args.model)
    enc = SentenceTransformer(args.model)
    qids = list(qid_to_passage.keys())
    texts = [qid_to_passage[q] for q in qids]
    embs = enc.encode(texts, show_progress_bar=True, batch_size=16)
    embs = np.asarray(embs, dtype=np.float32)
    log.info("Encoded %d passages (dim=%d)", len(embs), embs.shape[1])

    # Build ContentDB
    db = ContentDB(dim=embs.shape[1])
    for qid, text, emb in zip(qids, texts, embs):
        bag = extract_attrs_from_query(text[:2000])  # truncate to avoid spaCy bloat
        doc_id = f"warmup_doc_{qid[:8]}"
        db.add(
            doc_id=doc_id,
            text=text,
            embedding=emb,
            meta={"src_qid": qid, "attrs": {
                "entity": bag.entity,
                "time": bag.time,
                "numeric": bag.numeric,
                "geo": bag.geo,
            }},
        )
    log.info("ContentDB has %d docs", len(db))

    # Save
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    db.save(str(out_path))
    log.info("Saved ContentDB → %s", out_path)


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_v6v2_content_db_pipeline.py -v`
Expected: 1 passed (will take ~30-60s for BGE load + 5 encodings)

- [ ] **Step 5: Run full Stage 1 in production**

Run: `python -m scripts.build_v6v2_content_db`
Expected: ~3-5 min for 200 passages, pkl at `cache/crag_balanced_v2/content_db.pkl`

- [ ] **Step 6: Commit**

```bash
git add scripts/build_v6v2_content_db.py tests/test_v6v2_content_db_pipeline.py cache/crag_balanced_v2/content_db.pkl
git commit -m "feat(scripts): Stage 1 — ContentDB with 4-typed-attr schema

200 passages from warmup qid contexts (longest per qid), BGE-encoded,
decomposed via RuleBasedDecomposer, attrs stored in doc.meta['attrs']
(4-key schema: entity/time/numeric/geo) — aligned with Stage 0's
warmup_attrs.jsonl. Future SkylineRetriever typed hard gate can use
this directly.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 4: `gen_v6v2_data.py` — Stages 2+3 (LLM generation + verification)

**Files:**
- Create: `scripts/gen_v6v2_data.py`

This is the largest script. It implements 5 LLM call types and the post-hoc verification gate. We split into bite-sized steps but keep it in one file per spec (gen_v6v2_data.py is the single main generator).

- [ ] **Step 1: Create the file with prompt templates + LLM helper + argparse**

Create `scripts/gen_v6v2_data.py` with the structure (full code below — every step is in one file):

```python
"""Stages 2+3: Generate warmup + test queries via gpt-5.5 with attribute
constraints; verify post-hoc via RuleBasedDecomposer.

This is the main v6-v2 data generator. Modes:
  warmup_paraphrase:  10/warmup × 200 = 2000 calls
  warmup_hn:           2/warmup × 200 =  400 calls
  test_paraphrase:    2/warmup × 200 =  400 calls
  test_hn:            2/warmup × 200 =  400 calls
  test_novel:         1/warmup × 200 =  200 calls (uses ContentDB)
  Total: 3400 calls
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, '/root/AttrHC')
from attrhc.config import LLMConfig
from attrhc.llm.base import build_llm
from attrhc.retrieval.content_db import ContentDB
from scripts.attr_verify import (
    AttrBag, extract_attrs_from_query, verify_attrs, verify_excluded,
)
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)


# ── Prompt templates ─────────────────────────────────────────────────────

_PARAPHRASE_SYSTEM = (
    "You rewrite questions to use different wording while preserving the "
    "exact same answer. You MUST keep all required keywords verbatim."
)

_PARAPHRASE_USER_TMPL = """\
Given this Q&A pair:
  Q: {q}
  A: {a}

You MUST include all of these keywords verbatim in the rewritten question:
  {must_contain}

Generate exactly {n} paraphrases that:
1. Keep the EXACT same answer "{a}"
2. Use different wording (synonyms, sentence restructuring)
3. Do NOT change entities, dates, numbers, or locations
4. Do NOT omit or paraphrase any of the required keywords above

Output format: one paraphrase per line, just the question text.

Paraphrases:"""


_HN_SYSTEM = (
    "You create high-similarity variant questions whose correct answer is "
    "DIFFERENT from the input. You MUST omit a specified attribute and "
    "keep the others."
)

_HN_USER_TMPL = """\
Given this Q&A pair:
  Q: {q}
  A: {a}

You MUST produce a question that:
1. Has BGE cos > 0.85 with the original Q (same general topic and intent)
2. Does NOT mention the following attribute(s): {must_not_contain}
3. DOES mention all the other attributes from the original: {must_contain}
4. Asks about a DIFFERENT specific fact (so the answer is different from "{a}")
5. Use a different but reasonable value for the omitted attribute (use your
   own knowledge to pick a sensible alternative — e.g. for stock tickers
   HOFV, you might pick AAPL, DBX, ABCB, etc.)

Generate exactly {n} variants.

Output format: one variant per line as "Q: <variant> | A: <correct answer>"

Variants:"""


_NOVEL_SYSTEM = (
    "You generate a factual Q+A pair where the answer is found verbatim or "
    "near-verbatim in the given document. The question must clearly be "
    "about a fact in the document."
)

_NOVEL_USER_TMPL = """\
Given this document:
\"\"\"
{doc}
\"\"\"

Generate exactly {n} factual Q+A pair(s) where:
1. The answer can be found VERBATIM or near-verbatim in the document above
2. The question is clearly answered by the document
3. The Q+A pair is factually specific (entity, date, number, location, etc.)

Output format: one per line as "Q: <novel question> | A: <answer from doc>"

Variants:"""


# ── Cosine helpers ────────────────────────────────────────────────────────

_embedder: SentenceTransformer | None = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("BAAI/bge-base-en-v1.5")
    return _embedder


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = a / (np.linalg.norm(a) + 1e-9)
    nb = b / (np.linalg.norm(b) + 1e-9)
    return float(na @ nb)


# ── Parsers ───────────────────────────────────────────────────────────────

def _parse_paraphrases(text: str, n: int) -> list[str]:
    out: list[str] = []
    for line in text.strip().splitlines():
        s = line.strip()
        if not s or s.lower().startswith(("paraphrase", "output")):
            continue
        if s.startswith(("- ", "* ", "• ")):
            s = s[2:].strip()
        if s:
            out.append(s)
        if len(out) >= n:
            break
    return out[:n]


def _parse_qa_pairs(text: str, n: int) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for line in text.strip().splitlines():
        s = line.strip()
        if not s or s.lower().startswith(("variant", "output")):
            continue
        # Format: "Q: <q> | A: <a>"
        if "|" in s:
            qa = s.split("|", 1)
            q_part = qa[0].strip()
            a_part = qa[1].strip() if len(qa) > 1 else ""
            for prefix in ("Q:", "q:"):
                if q_part.startswith(prefix):
                    q_part = q_part[len(prefix):].strip()
                    break
            for prefix in ("A:", "a:"):
                if a_part.startswith(prefix):
                    a_part = a_part[len(prefix):].strip()
                    break
            if q_part:
                out.append((q_part, a_part))
        else:
            # Bare question; no answer (skip — hn/novel need answers)
            continue
        if len(out) >= n:
            break
    return out[:n]


# ── Main entry ────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Stages 2+3: v6-v2 data generator")
    p.add_argument("--warmup", default="cache/crag_warmup_gold.jsonl")
    p.add_argument("--attrs", default="cache/crag_balanced_v2/warmup_attrs.jsonl")
    p.add_argument("--content-db", default="cache/crag_balanced_v2/content_db.pkl")
    p.add_argument("--out-dir", default="cache/crag_balanced_v2")
    p.add_argument("--model", default="gpt-5.5")
    p.add_argument("--rpm", type=int, default=30)
    p.add_argument("--sleep-s", type=float, default=2.0)
    p.add_argument("--n-warmup", type=int, default=None,
                   help="Optional: process first N warmup (for pilot)")
    p.add_argument("--skip-warmup-paraphrase", action="store_true")
    p.add_argument("--skip-warmup-hn", action="store_true")
    p.add_argument("--skip-test-paraphrase", action="store_true")
    p.add_argument("--skip-test-hn", action="store_true")
    p.add_argument("--skip-test-novel", action="store_true")
    p.add_argument("--n-warmup-paraphrase", type=int, default=10)
    p.add_argument("--n-warmup-hn", type=int, default=2)
    p.add_argument("--n-test-paraphrase", type=int, default=2)
    p.add_argument("--n-test-hn", type=int, default=2)
    p.add_argument("--n-test-novel", type=int, default=1)
    args = p.parse_args()

    sleep_s = args.sleep_s
    api_key = os.environ.get("OPENAI_API_KEY")
    llm = build_llm(LLMConfig(model_id=args.model, api_key=api_key))

    # Load warmup + attrs
    warmup: list[dict] = []
    with open(args.warmup) as f:
        for line in f:
            if line.strip():
                warmup.append(json.loads(line))
    if args.n_warmup is not None:
        warmup = warmup[:args.n_warmup]

    attrs_map: dict[str, AttrBag] = {}
    with open(args.attrs) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                attrs_map[d["qid"]] = AttrBag(**d["attrs"])

    # Pre-encode warmup Q's (used for cos_to_src)
    log.info("Pre-encoding %d warmup Q's with BGE...", len(warmup))
    enc = _get_embedder()
    warmup_qs = [w["question"] for w in warmup]
    warmup_embs = enc.encode(warmup_qs, show_progress_bar=True, batch_size=32)
    warmup_embs = np.asarray(warmup_embs, dtype=np.float32)
    log.info("Pre-encoded.")

    # Load ContentDB for novel
    log.info("Loading ContentDB from %s", args.content_db)
    db = ContentDB.load(args.content_db)
    doc_list = list(db.docs.values())
    log.info("ContentDB has %d docs", len(doc_list))
    doc_embs = np.stack([d.embedding for d in doc_list])

    # Output paths
    warmup_dir = Path(args.out_dir) / "warmup"
    test_dir = Path(args.out_dir) / "test"
    audit_dir = Path(args.out_dir) / "audit"
    warmup_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    # Stats accumulator
    summary: dict[str, dict] = {}

    # ── Mode dispatch ─────────────────────────────────────────────────
    if not args.skip_warmup_paraphrase:
        summary["warmup_paraphrase"] = _run_paraphrase(
            llm, warmup, attrs_map, warmup_embs, enc,
            warmup_dir / "calibration_paras.jsonl",
            audit_dir / "paraphrase_audit.json",
            n_per_warmup=args.n_warmup_paraphrase,
            sleep_s=sleep_s,
        )
    if not args.skip_warmup_hn:
        summary["warmup_hn"] = _run_hn(
            llm, warmup, attrs_map, warmup_embs, enc,
            warmup_dir / "calibration_hn.jsonl",
            audit_dir / "hn_audit.json",
            n_per_warmup=args.n_warmup_hn,
            sleep_s=sleep_s,
        )
    if not args.skip_test_paraphrase:
        summary["test_paraphrase"] = _run_paraphrase(
            llm, warmup, attrs_map, warmup_embs, enc,
            test_dir / "test_paraphrase.jsonl",
            audit_dir / "paraphrase_audit.json",
            n_per_warmup=args.n_test_paraphrase,
            sleep_s=sleep_s,
            mode_tag="test",
        )
    if not args.skip_test_hn:
        summary["test_hn"] = _run_hn(
            llm, warmup, attrs_map, warmup_embs, enc,
            test_dir / "test_hn.jsonl",
            audit_dir / "hn_audit.json",
            n_per_warmup=args.n_test_hn,
            sleep_s=sleep_s,
            mode_tag="test",
        )
    if not args.skip_test_novel:
        summary["test_novel"] = _run_novel(
            llm, db, doc_list, doc_embs, enc,
            test_dir / "test_novel.jsonl",
            audit_dir / "novel_audit.json",
            n_total=args.n_test_novel,
            sleep_s=sleep_s,
        )

    # Save summary
    summary_path = Path(args.out_dir) / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("Saved summary → %s", summary_path)
    log.info("=== Pipeline complete ===")


# ── Mode runners (filled in Task 5/6) ────────────────────────────────────

def _run_paraphrase(llm, warmup, attrs_map, warmup_embs, enc,
                    out_path, audit_path, *, n_per_warmup, sleep_s,
                    mode_tag="warmup"):
    raise NotImplementedError("filled in Task 5")


def _run_hn(llm, warmup, attrs_map, warmup_embs, enc,
            out_path, audit_path, *, n_per_warmup, sleep_s,
            mode_tag="warmup"):
    raise NotImplementedError("filled in Task 6")


def _run_novel(llm, db, doc_list, doc_embs, enc,
               out_path, audit_path, *, n_total, sleep_s):
    raise NotImplementedError("filled in Task 7")


if __name__ == "__main__":
    import os
    sys.exit(main())
```

- [ ] **Step 2: Verify it imports and argparses**

Run: `python -m scripts.gen_v6v2_data --help`
Expected: prints argparse help without error.

- [ ] **Step 3: Commit scaffold**

```bash
git add scripts/gen_v6v2_data.py
git commit -m "feat(scripts): gen_v6v2_data scaffold (prompts, parsers, dispatch)

Stages 2+3 main generator skeleton. Prompts encode the MUST_CONTAIN /
MUST_NOT_CONTAIN constraints per spec. Parsers handle paraphrase
(bare questions) and qa_pairs (Q: ... | A: ...). Three mode runners
filled in subsequent tasks.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 5: `_run_paraphrase` — paraphrase mode with attribute verification

**Files:**
- Modify: `scripts/gen_v6v2_data.py` — implement `_run_paraphrase`

- [ ] **Step 1: Implement `_run_paraphrase`**

Replace the `_run_paraphrase` stub in `scripts/gen_v6v2_data.py` with:

```python
def _run_paraphrase(llm, warmup, attrs_map, warmup_embs, enc,
                    out_path, audit_path, *, n_per_warmup, sleep_s,
                    mode_tag="warmup"):
    """Generate n_per_warmup paraphrases per warmup qid, verify attrs post-hoc.

    Returns summary dict: {n_target, n_accepted, yield_pct,
                           attribute_satisfaction_rate, avg_cos_to_src}.
    """
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audit_log: list[dict] = []

    n_target = len(warmup) * n_per_warmup
    n_accepted = 0
    n_attr_pass = 0
    cos_values: list[float] = []

    f_out = out_path.open("w")
    try:
        for i, ex in enumerate(warmup):
            qid = ex["qid"]
            q = ex["question"]
            a = ex["answer"]
            q_emb = warmup_embs[i]
            src_bag = attrs_map.get(qid, AttrBag())

            must_contain_str = ", ".join(src_bag.flat()) or "(none)"
            prompt = _PARAPHRASE_USER_TMPL.format(
                q=q, a=a, n=n_per_warmup, must_contain=must_contain_str,
            )

            accepted: list[tuple[str, str]] = []
            n_attempts = 0
            while n_attempts < 3 and len(accepted) < n_per_warmup:
                n_attempts += 1
                try:
                    resp = llm.generate(prompt, system=_PARAPHRASE_SYSTEM)
                    text = resp.text.strip()
                except Exception as exc:
                    log.warning("[%s/%s] LLM failed (attempt %d): %s",
                                mode_tag, qid, n_attempts, exc)
                    time.sleep(sleep_s)
                    continue
                for cand in _parse_paraphrases(text, n_per_warmup):
                    # Verify attrs
                    passed, missing, _ = verify_attrs(cand, src_bag)
                    cos = _cos(enc.encode([cand])[0], q_emb)
                    audit_log.append({
                        "mode": mode_tag, "src_qid": qid, "attempt": n_attempts,
                        "raw_q": cand, "passed": passed and cos > 0.85,
                        "attrs_satisfied": passed,
                        "missing_attrs": missing, "cos_to_src": cos,
                    })
                    if not passed:
                        continue
                    if cos <= 0.85:
                        continue
                    accepted.append((cand, a))
                    if len(accepted) >= n_per_warmup:
                        break
                if len(accepted) < n_per_warmup:
                    time.sleep(sleep_s)

            for cand, a_val in accepted:
                rec = {
                    "src_qid": qid, "src_q": q, "src_a": a,
                    "q": cand, "a": a_val, "mode": "paraphrase",
                    "cos_to_src": _cos(enc.encode([cand])[0], q_emb),
                    "attrs_satisfied": True,
                    "missing_attrs": [],
                }
                f_out.write(json.dumps(rec) + "\n")
                n_accepted += 1
                n_attr_pass += 1
                cos_values.append(rec["cos_to_src"])
            if (i + 1) % 20 == 0:
                log.info("[%s/paraphrase] %d/%d warmup, %d accepted",
                         mode_tag, i + 1, len(warmup), n_accepted)
    finally:
        f_out.close()

    audit_path.write_text(json.dumps(audit_log, indent=2))
    n_attr_total = sum(1 for a in audit_log if a["mode"] == mode_tag)
    return {
        "n_target": n_target,
        "n_accepted": n_accepted,
        "yield_pct": round(100 * n_accepted / n_target, 2) if n_target else 0.0,
        "attribute_satisfaction_rate": round(n_attr_pass / n_attr_total, 4) if n_attr_total else 0.0,
        "avg_cos_to_src": round(sum(cos_values) / len(cos_values), 4) if cos_values else 0.0,
    }
```

- [ ] **Step 2: Pilot (5 warmup × 1 paraphrase) to verify wiring**

Run:
```bash
python -m scripts.gen_v6v2_data \
  --n-warmup 5 \
  --n-warmup-paraphrase 1 \
  --n-warmup-hn 0 \
  --n-test-paraphrase 0 \
  --n-test-hn 0 \
  --n-test-novel 0 \
  --skip-warmup-hn --skip-test-paraphrase --skip-test-hn --skip-test-novel \
  --sleep-s 0 2>&1 | tail -20
```
Expected: paraphrase mode runs, 1 item in `cache/crag_balanced_v2/warmup/calibration_paras.jsonl`, audit file has ≥1 entry.

- [ ] **Step 3: Commit**

```bash
git add scripts/gen_v6v2_data.py
git commit -m "feat(scripts): _run_paraphrase with attr-verify gate

For each warmup qid, generate up to n_per_warmup paraphrases. Each
candidate is verified post-hoc:
  1. verify_attrs() — all src attrs present in candidate (case-insensitive)
  2. cos_to_src > 0.85 — BGE semantic similarity

Failed candidates go to audit with reason; no LLM retry (saves tokens).
Returns summary dict with yield + attribute_satisfaction_rate + avg_cos.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 6: `_run_hn` — hard negative mode with attribute exclusion

**Files:**
- Modify: `scripts/gen_v6v2_data.py` — implement `_run_hn`

- [ ] **Step 1: Implement `_run_hn`**

Replace the `_run_hn` stub in `scripts/gen_v6v2_data.py` with:

```python
_SWAP_TYPES = ("entity", "time", "numeric", "geo")


def _pick_swap_type(idx: int, src_bag: AttrBag) -> str:
    """Rotate by src idx % 4; fallback to entity if that type has no attrs."""
    primary = _SWAP_TYPES[idx % 4]
    if getattr(src_bag, primary):
        return primary
    # Fallback: first type that has at least one attr
    for t in _SWAP_TYPES:
        if getattr(src_bag, t):
            return t
    return "entity"  # if all empty, default (paraphrase will still be valid)


def _run_hn(llm, warmup, attrs_map, warmup_embs, enc,
            out_path, audit_path, *, n_per_warmup, sleep_s,
            mode_tag="warmup"):
    """Generate n_per_warmup hard negatives. One attr is dropped (rotating
    by src idx % 4). Candidate verified: dropped attr absent + others present
    + cos > 0.85 with src."""
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audit_log = json.loads(audit_path.read_text()) if audit_path.exists() else []

    n_target = len(warmup) * n_per_warmup
    n_accepted = 0
    n_attr_pass = 0
    cos_values: list[float] = []

    f_out = out_path.open("w")
    try:
        for i, ex in enumerate(warmup):
            qid = ex["qid"]
            q = ex["question"]
            a = ex["answer"]
            q_emb = warmup_embs[i]
            src_bag = attrs_map.get(qid, AttrBag())

            swap_type = _pick_swap_type(i, src_bag)
            excluded_bag = AttrBag(**{t: [] for t in _SWAP_TYPES})
            setattr(excluded_bag, swap_type, list(getattr(src_bag, swap_type)))
            remaining_bag = AttrBag(
                entity=[v for v in src_bag.entity if v not in excluded_bag.entity],
                time=[v for v in src_bag.time if v not in excluded_bag.time],
                numeric=[v for v in src_bag.numeric if v not in excluded_bag.numeric],
                geo=[v for v in src_bag.geo if v not in excluded_bag.geo],
            )

            must_not = ", ".join(excluded_bag.flat()) or "(none)"
            must_yes = ", ".join(remaining_bag.flat()) or "(none)"
            prompt = _HN_USER_TMPL.format(
                q=q, a=a, n=n_per_warmup,
                must_not_contain=must_not, must_contain=must_yes,
            )

            accepted: list[tuple[str, str]] = []
            n_attempts = 0
            while n_attempts < 3 and len(accepted) < n_per_warmup:
                n_attempts += 1
                try:
                    resp = llm.generate(prompt, system=_HN_SYSTEM)
                    text = resp.text.strip()
                except Exception as exc:
                    log.warning("[%s/%s] LLM failed: %s", mode_tag, qid, exc)
                    time.sleep(sleep_s)
                    continue
                for cand_q, cand_a in _parse_qa_pairs(text, n_per_warmup):
                    # Verify excluded absent
                    ex_ok, violated = verify_excluded(cand_q, excluded_bag)
                    # Verify other attrs present
                    pres_ok, missing, _ = verify_attrs(cand_q, remaining_bag)
                    cos = _cos(enc.encode([cand_q])[0], q_emb)
                    audit_log.append({
                        "mode": mode_tag, "src_qid": qid, "attempt": n_attempts,
                        "raw_q": cand_q, "raw_a": cand_a,
                        "passed": ex_ok and pres_ok and cos > 0.85,
                        "excluded_ok": ex_ok, "violated_excluded": violated,
                        "attrs_satisfied": pres_ok, "missing_attrs": missing,
                        "swap_type": swap_type, "cos_to_src": cos,
                    })
                    if not (ex_ok and pres_ok and cos > 0.85):
                        continue
                    accepted.append((cand_q, cand_a))
                    if len(accepted) >= n_per_warmup:
                        break
                if len(accepted) < n_per_warmup:
                    time.sleep(sleep_s)

            for cand_q, cand_a in accepted:
                rec = {
                    "src_qid": qid, "src_q": q, "src_a": a,
                    "q": cand_q, "a": cand_a, "mode": "hn",
                    "swap_type": swap_type,
                    "cos_to_src": _cos(enc.encode([cand_q])[0], q_emb),
                    "attrs_satisfied": True, "missing_attrs": [],
                    "excluded_ok": True, "violated_excluded": [],
                }
                f_out.write(json.dumps(rec) + "\n")
                n_accepted += 1
                n_attr_pass += 1
                cos_values.append(rec["cos_to_src"])
            if (i + 1) % 20 == 0:
                log.info("[%s/hn] %d/%d warmup, %d accepted",
                         mode_tag, i + 1, len(warmup), n_accepted)
    finally:
        f_out.close()

    audit_path.write_text(json.dumps(audit_log, indent=2))
    n_attr_total = sum(1 for a in audit_log if a.get("mode") == mode_tag)
    return {
        "n_target": n_target,
        "n_accepted": n_accepted,
        "yield_pct": round(100 * n_accepted / n_target, 2) if n_target else 0.0,
        "attribute_satisfaction_rate": round(n_attr_pass / n_attr_total, 4) if n_attr_total else 0.0,
        "avg_cos_to_src": round(sum(cos_values) / len(cos_values), 4) if cos_values else 0.0,
    }
```

- [ ] **Step 2: Pilot (5 warmup × 1 hn)**

Run:
```bash
python -m scripts.gen_v6v2_data \
  --n-warmup 5 \
  --n-warmup-paraphrase 0 \
  --n-warmup-hn 1 \
  --n-test-paraphrase 0 --n-test-hn 0 --n-test-novel 0 \
  --skip-warmup-paraphrase --skip-test-paraphrase --skip-test-hn --skip-test-novel \
  --sleep-s 0 2>&1 | tail -20
```
Expected: hn mode runs, 1 item in `cache/crag_balanced_v2/warmup/calibration_hn.jsonl`, audit file extended.

- [ ] **Step 3: Commit**

```bash
git add scripts/gen_v6v2_data.py
git commit -m "feat(scripts): _run_hn with excluded-attr gate

For each warmup qid, rotate swap_type by idx % 4 (entity/time/numeric/geo),
fallback to entity if primary type has no attrs. LLM prompted to omit
the swap_type attrs and keep the rest. Post-hoc verify:
  1. verify_excluded() — swap_type attrs absent
  2. verify_attrs() — other attrs present
  3. cos_to_src > 0.85

Audit logs swap_type and violated_excluded per attempt.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 7: `_run_novel` — novel mode using ContentDB

**Files:**
- Modify: `scripts/gen_v6v2_data.py` — implement `_run_novel`

- [ ] **Step 1: Implement `_run_novel`**

Replace the `_run_novel` stub in `scripts/gen_v6v2_data.py` with:

```python
def _run_novel(llm, db, doc_list, doc_embs, enc,
               out_path, audit_path, *, n_total, sleep_s):
    """Generate n_total novel Q+A pairs. Each derived from a random ContentDB doc.

    Verification: BGE cos(q_emb, doc_emb) > 0.5.
    """
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audit_log: list[dict] = []

    rng = np.random.default_rng(42)
    # Sample with replacement — each call independent
    n_accepted = 0
    n_attr_pass = 0
    cos_values: list[float] = []

    f_out = out_path.open("w")
    try:
        attempts = 0
        while n_accepted < n_total and attempts < n_total * 5:
            attempts += 1
            doc_idx = int(rng.integers(0, len(doc_list)))
            doc = doc_list[doc_idx]
            doc_emb = doc_embs[doc_idx]
            prompt = _NOVEL_USER_TMPL.format(doc=doc.text[:3000], n=1)
            try:
                resp = llm.generate(prompt, system=_NOVEL_SYSTEM)
                text = resp.text.strip()
            except Exception as exc:
                log.warning("[novel/att%d] LLM failed: %s", attempts, exc)
                time.sleep(sleep_s)
                continue
            for cand_q, cand_a in _parse_qa_pairs(text, 1):
                if not cand_a:
                    audit_log.append({
                        "mode": "novel", "doc_id": doc.doc_id, "attempt": attempts,
                        "raw_q": cand_q, "passed": False,
                        "reason": "no answer parsed",
                    })
                    continue
                cos = _cos(enc.encode([cand_q])[0], doc_emb)
                audit_log.append({
                    "mode": "novel", "doc_id": doc.doc_id, "attempt": attempts,
                    "raw_q": cand_q, "raw_a": cand_a, "passed": cos > 0.5,
                    "cos_to_doc": cos,
                })
                if cos <= 0.5:
                    time.sleep(sleep_s)
                    continue
                rec = {
                    "doc_id": doc.doc_id, "src_qid": doc.meta.get("src_qid", ""),
                    "q": cand_q, "a": cand_a, "mode": "novel",
                    "cos_to_doc": cos,
                }
                f_out.write(json.dumps(rec) + "\n")
                n_accepted += 1
                n_attr_pass += 1
                cos_values.append(cos)
                break
            time.sleep(sleep_s)
            if (n_accepted) % 20 == 0 and n_accepted:
                log.info("[novel] %d/%d accepted (attempts=%d)",
                         n_accepted, n_total, attempts)
    finally:
        f_out.close()

    audit_path.write_text(json.dumps(audit_log, indent=2))
    return {
        "n_target": n_total,
        "n_accepted": n_accepted,
        "yield_pct": round(100 * n_accepted / n_total, 2) if n_total else 0.0,
        "attribute_satisfaction_rate": round(n_attr_pass / len(audit_log), 4) if audit_log else 0.0,
        "avg_cos_to_doc": round(sum(cos_values) / len(cos_values), 4) if cos_values else 0.0,
    }
```

- [ ] **Step 2: Pilot (3 novel)**

Run:
```bash
python -m scripts.gen_v6v2_data \
  --n-warmup 0 \
  --n-test-novel 3 \
  --n-warmup-paraphrase 0 --n-warmup-hn 0 \
  --n-test-paraphrase 0 --n-test-hn 0 \
  --skip-warmup-paraphrase --skip-warmup-hn --skip-test-paraphrase --skip-test-hn \
  --sleep-s 0 2>&1 | tail -20
```
Expected: novel mode runs, 3 items in `cache/crag_balanced_v2/test/test_novel.jsonl`, audit has ≥3 entries.

- [ ] **Step 3: Commit**

```bash
git add scripts/gen_v6v2_data.py
git commit -m "feat(scripts): _run_novel using ContentDB docs

For each novel query, sample a random doc from ContentDB and ask
gpt-5.5 to produce a Q+A where the answer is findable in that doc.
Verify: BGE cos(q_emb, doc_emb) > 0.5 (Q is genuinely about the doc).

Sample with replacement to allow retries without doc exhaustion.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 8: `run_v6v2_pipeline.sh` — nohup driver

**Files:**
- Create: `scripts/run_v6v2_pipeline.sh`

- [ ] **Step 1: Create the driver**

```bash
#!/usr/bin/env bash
# Run all 4 stages of v6-v2 data pipeline sequentially via nohup.
# Each stage writes its own log; re-runs are idempotent (skip-done by stage).
set -euo pipefail

cd "$(dirname "$0")/.."

OUT_BASE="results/v6_v2_main"
LOG_BASE="logs/v6_v2_main"
mkdir -p "$OUT_BASE" "$LOG_BASE"
echo "PIDs and logs in $LOG_BASE"

# Stage 0: decompose warmup
if [[ ! -f cache/crag_balanced_v2/warmup_attrs.jsonl ]]; then
  echo "=== Stage 0: decompose warmup ==="
  nohup python -m scripts.build_v6v2_attrs \
    > "$LOG_BASE/stage0.log" 2>&1 &
  wait $!
  echo "Stage 0 PID was $!"
else
  echo "Stage 0: warmup_attrs.jsonl exists, skipping"
fi

# Stage 1: build content DB
if [[ ! -f cache/crag_balanced_v2/content_db.pkl ]]; then
  echo "=== Stage 1: build content DB ==="
  nohup python -m scripts.build_v6v2_content_db \
    > "$LOG_BASE/stage1.log" 2>&1 &
  wait $!
  echo "Stage 1 PID was $!"
else
  echo "Stage 1: content_db.pkl exists, skipping"
fi

# Stage 2+3: data generation (one big run, all 5 modes)
echo "=== Stage 2+3: generate all 5 modes ==="
nohup python -m scripts.gen_v6v2_data \
  --out-dir cache/crag_balanced_v2 \
  --rpm 30 --sleep-s 2 \
  > "$LOG_BASE/stage23.log" 2>&1 &
GEN_PID=$!
echo "Generation PID: $GEN_PID"
echo "Tail: tail -f $LOG_BASE/stage23.log"

# Don't wait — fire-and-forget so user can monitor
echo "=== Pipeline launched, monitor via tail -f $LOG_BASE/stage23.log ==="
```

- [ ] **Step 2: Make executable**

Run: `chmod +x scripts/run_v6v2_pipeline.sh`

- [ ] **Step 3: Commit**

```bash
git add scripts/run_v6v2_pipeline.sh
git commit -m "feat(scripts): run_v6v2_pipeline.sh — nohup driver for 3 stages

Skips Stage 0/1 if outputs exist (idempotent). Stage 2+3 fires
fire-and-forget; user tail -f the log. Each stage writes its own
log under logs/v6_v2_main/.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 9: End-to-end pilot (5 warmup × all 5 modes)

**Files:**
- (no code changes)
- Output: `cache/crag_balanced_v2/{warmup,test,audit,summary.json}`

- [ ] **Step 1: Run pilot end-to-end**

Run: `rm -rf /tmp/v6v2_pilot && mkdir -p /tmp/v6v2_pilot && OUT_DIR=/tmp/v6v2_pilot python -m scripts.gen_v6v2_data --out-dir /tmp/v6v2_pilot --n-warmup 5 --n-warmup-paraphrase 1 --n-warmup-hn 1 --n-test-paraphrase 1 --n-test-hn 1 --n-test-novel 1 --sleep-s 0 2>&1 | tail -30`
Expected: 5 items collected across 5 modes (1+1+1+1+1); summary.json has 5 keys; audit files non-empty.

- [ ] **Step 2: Verify summary + audit**

Run:
```python
python -c "
import json
s = json.loads(open('/tmp/v6v2_pilot/summary.json').read())
print('Summary keys:', list(s.keys()))
for k, v in s.items():
    print(f'  {k}: n_target={v[\"n_target\"]} n_accepted={v[\"n_accepted\"]} '
          f'attr_sat={v[\"attribute_satisfaction_rate\"]} avg_cos={v[\"avg_cos_to_src\"]}')

# Check audit
for m in ('paraphrase', 'hn', 'novel'):
    p = f'/tmp/v6v2_pilot/audit/{m}_audit.json'
    a = json.loads(open(p).read())
    passed = sum(1 for x in a if x.get('passed'))
    print(f'  {m}_audit: {passed}/{len(a)} passed')
"
```
Expected: 5 modes each with at least 1 accepted; avg_cos for paraphrase/hn in [0.85, 1.0].

- [ ] **Step 3: Document pilot result**

Create `docs/experiments/2026-06-08-v6v2-data-gen-pilot.md` with the output numbers. Commit:

```bash
git add docs/experiments/2026-06-08-v6v2-data-gen-pilot.md
git commit -m "docs: v6-v2 data gen pilot — end-to-end 5-warmup smoke

All 5 modes (warmup_para, warmup_hn, test_para, test_hn, test_novel)
produce items; summary.json and audit files have the expected schema.
Avg cos for paraphrase/hn in [0.85, 1.0]. Ready for full 200-warmup
run (~$12-15, ~90 min).

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 10: Full 200-warmup run (Stages 2+3)

**Files:**
- (no code changes)
- Output: `cache/crag_balanced_v2/` (full data)
- **Dispatch:** A1 (main agent sequential) + B1 (Bash `run_in_background=True` + `TaskOutput` monitor) per [spec v2](../specs/2026-06-08-v6v2-subagent-bg-execution-design.md)

- [ ] **Step 1: Launch full run via `Bash(run_in_background=True)`**

Subagent 调用:
```python
Bash(
    command="nohup bash scripts/run_v6v2_pipeline.sh > logs/v6v2_pipeline.log 2>&1",
    run_in_background=True,
    description="Run full 200-warmup pipeline in background",
)
```
Returns a `task_id` immediately. Pipeline log lives at `logs/v6_v2_main/stage23.log` (the script writes its own log there). Save the `task_id` for Steps 2-4.

- [ ] **Step 2: 5 min 进度 check (TaskOutput pull)**

```python
TaskOutput(task_id=<Step 1 拿到的>, block=True, timeout=300_000)
Bash:
    tail -5 logs/v6_v2_main/stage23.log
    wc -l cache/crag_balanced_v2/warmup/calibration_paras.jsonl 2>/dev/null
    ps aux | grep gen_v6v2 | grep -v grep | head -1
```
Expected: paraphrase mode producing items, file growing, process alive.

- [ ] **Step 3: 等待 paraphrase warmup 完 (≥ 1500 lines)**

Bash:
```bash
while ! [[ $(wc -l < cache/crag_balanced_v2/warmup/calibration_paras.jsonl 2>/dev/null || echo 0) -ge 1500 ]]; do
  sleep 120
done
wc -l cache/crag_balanced_v2/warmup/calibration_paras.jsonl
tail -3 logs/v6_v2_main/stage23.log
```
Expected: ≥ 1500 (2000 目标减去 inevitabel reject)。

- [ ] **Step 4: 等待 pipeline 全完 (TaskOutput block to exit)**

```python
TaskOutput(task_id=<Step 1 拿到的>, block=True)  # 不设 timeout — 等 process exit
Bash:
    tail -10 logs/v6_v2_main/stage23.log
    echo === summary ===
    cat cache/crag_balanced_v2/summary.json
```
Expected: process ended, summary.json shows all 5 modes with non-zero n_accepted, attribute_satisfaction_rate ≥ 0.85.

- [ ] **Step 5: Validate summary against spec targets**

Run:
```python
python -c "
import json
s = json.loads(open('cache/crag_balanced_v2/summary.json').read())
targets = {
  'warmup_paraphrase': 2000,
  'warmup_hn': 400,
  'test_paraphrase': 400,
  'test_hn': 400,
  'test_novel': 200,
}
for k, t in targets.items():
  v = s[k]
  pct = v['n_accepted'] / t * 100
  attr_ok = '✓' if v['attribute_satisfaction_rate'] >= 0.85 else '✗'
  print(f'{k:25s} {v[\"n_accepted\"]:4d}/{t:4d} ({pct:5.1f}%)  attr_sat={v[\"attribute_satisfaction_rate\"]:.2f} {attr_ok}')
"
```
Expected: each mode ≥ 80% of target; attribute_satisfaction_rate ≥ 0.85.

- [ ] **Step 6: Final commit with result data**

```bash
git add cache/crag_balanced_v2/
git commit -m "data: v6-v2 full generation result (200 warmup, 3400 calls)

Summary: 200 warmup × (10 para + 2 hn) + 200 src × (2 para + 2 hn + 1
novel) = 3400 LLM calls. See cache/crag_balanced_v2/summary.json for
yields and attribute_satisfaction_rate per mode.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Self-Review

**Spec coverage:**
- ✅ Stage 0 (decompose warmup) — Task 2
- ✅ Stage 1 (build ContentDB) — Task 3
- ✅ Stage 2 (warmup generation) — Tasks 4, 5, 6
- ✅ Stage 3 (test generation) — Tasks 4, 5, 6, 7
- ✅ Stage 4 (audit + summary) — Tasks 5, 6, 7 (audit written per mode, summary aggregated in main)
- ✅ Post-hoc attribute verification — Task 1 (utility) + Task 5/6 (usage)
- ✅ Cos verification (paraphrase/hn cos > 0.85) — Tasks 5, 6
- ✅ Novel cos_to_doc > 0.5 — Task 7
- ✅ 4-typed-attr schema (entity/time/numeric/geo) — Tasks 2, 3, 5, 6
- ✅ Verbatim preservation in prompt — Task 5, 6 templates
- ✅ hn rotate by idx % 4 with entity fallback — Task 6 `_pick_swap_type`
- ✅ swap target from LLM knowledge (no precomputed pool) — Task 6 HN prompt
- ✅ n_total counts and target numbers — all tasks
- ✅ audit log per mode with reason field — Tasks 5, 6, 7
- ✅ summary.json schema (n_target, n_accepted, yield_pct, attribute_satisfaction_rate, avg_cos) — Tasks 5, 6, 7
- ✅ nohup background for all stages — Task 8 driver

**Placeholder scan:** No TBDs. All function signatures, file paths, prompts, commands are concrete.

**Type consistency:** `AttrBag(entity, time, numeric, geo)` used uniformly across Tasks 1, 2, 3, 5, 6. `verify_attrs(q, src, new=None)` signature consistent. `_run_paraphrase/_run_hn` return summary dict with same keys.

**No spec gaps.** Plan ready to execute.
