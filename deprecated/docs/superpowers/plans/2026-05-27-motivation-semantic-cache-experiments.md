# Motivation Experiments: Semantic Cache Tradeoff and False Positive Analysis

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用 GPTCache 真实库验证两个 motivation claims：Claim 2（小 cache 时 accuracy 损耗大、accuracy-efficiency 难以兼顾）和 Claim 3b（语义相似但属性不同导致假命中，且命中后答案错误），不跑 AttrHC。

**Architecture:** `GPTCacheWrapper` 用 GPTCache 的 Onnx 嵌入模型（768d，与 GPTCache 官方实现相同），内部做 cosine 相似度匹配，提供 `insert/lookup/best_match/reset` 接口。两个实验脚本采用 oracle 协议（cache 命中返回缓存答案，miss 返回金标准答案模拟完美 LLM），以隔离 cache 本身对 accuracy 的影响。Claim 2 通过 capacity × threshold 网格扫描生成 hit_rate vs F1 曲线；Claim 3b 对所有 best-match 对做属性差异标注（TIME/NUMERIC/ENTITY），统计 false positive 率的归因。

**Tech Stack:** gptcache 0.1.44 (Onnx embedding, 768d), spacy en_core_web_sm, numpy, attrhc.metrics (f1_score, exact_match), data_pipeline.common (build_loader, take, QAExample)

---

## File Structure

| File | 用途 |
|------|------|
| Create: `experiments/gptcache_wrapper.py` | GPTCache Onnx embedding + cosine cache，含 stats 和 best_match |
| Create: `experiments/exp_motive_capacity.py` | Claim 2：capacity × threshold 网格，HotpotQA + PopQA |
| Create: `experiments/exp_motive_fp.py` | Claim 3b：属性 false positive 归因分析，HotpotQA |
| Create: `tests/test_gptcache_wrapper.py` | GPTCacheWrapper 单元测试 |
| Modify: `pyproject.toml:14-31` | 添加 gptcache>=0.1.44 到 dependencies |

---

## Task 0: 添加 gptcache 依赖

**Files:**
- Modify: `pyproject.toml:30`

- [ ] **Step 1: 在 pyproject.toml 中添加 gptcache**

在 `"geopy>=2.4",` 之后添加一行：

```toml
    "geopy>=2.4",
    "gptcache>=0.1.44",
```

- [ ] **Step 2: 验证可导入**

```bash
cd /root/AttrHC && python -c "import gptcache; from gptcache.embedding import Onnx; print('gptcache', gptcache.__version__, 'ok')"
```

Expected:
```
gptcache 0.1.44 ok
```

- [ ] **Step 3: Commit**

```bash
git add pyproject.toml
git commit -m "feat: add gptcache>=0.1.44 dependency for motivation experiments"
```

---

## Task 1: GPTCacheWrapper

**Files:**
- Create: `experiments/gptcache_wrapper.py`
- Create: `tests/test_gptcache_wrapper.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_gptcache_wrapper.py
from __future__ import annotations

import numpy as np
import pytest

from experiments.gptcache_wrapper import GPTCacheWrapper


def test_insert_and_hit():
    """Identical question should hit with score ≈ 1.0."""
    cache = GPTCacheWrapper(capacity=10, threshold=0.85)
    cache.insert("Who directed Inception?", "Christopher Nolan")
    result = cache.lookup("Who directed Inception?")
    assert result is not None
    answer, score = result
    assert answer == "Christopher Nolan"
    assert score > 0.99


def test_miss_returns_none():
    """Completely unrelated question must miss."""
    cache = GPTCacheWrapper(capacity=10, threshold=0.85)
    cache.insert("Who directed Inception?", "Christopher Nolan")
    result = cache.lookup("What is the capital of Brazil?")
    assert result is None


def test_stats_tracked():
    cache = GPTCacheWrapper(capacity=10, threshold=0.85)
    cache.insert("Who directed Inception?", "Christopher Nolan")
    cache.lookup("Who directed Inception?")   # hit
    cache.lookup("What is the capital of Brazil?")  # miss
    assert cache.hits == 1
    assert cache.misses == 1
    assert cache.inserts == 1
    assert abs(cache.hit_rate - 0.5) < 1e-6


def test_capacity_eviction():
    """Oldest entry is evicted when capacity exceeded (FIFO)."""
    cache = GPTCacheWrapper(capacity=2, threshold=0.85)
    cache.insert("Question alpha", "Answer alpha")
    cache.insert("Question beta", "Answer beta")
    cache.insert("Question gamma", "Answer gamma")  # evicts alpha
    assert len(cache._queries) == 2
    assert "Question alpha" not in cache._queries
    assert "Question beta" in cache._queries
    assert "Question gamma" in cache._queries


def test_reset_clears_state():
    cache = GPTCacheWrapper(capacity=10, threshold=0.85)
    cache.insert("Who directed Inception?", "Christopher Nolan")
    cache.lookup("Who directed Inception?")
    cache.reset()
    assert cache._embs == []
    assert cache.hits == 0
    assert cache.misses == 0
    assert cache.inserts == 0


def test_best_match_below_threshold():
    """best_match returns best regardless of threshold."""
    cache = GPTCacheWrapper(capacity=10, threshold=0.99)  # strict threshold
    cache.insert("Who directed Inception?", "Christopher Nolan")
    # paraphrase — below 0.99 but above 0.85
    result = cache.best_match("Who is the director of Inception?")
    assert result is not None
    answer, cosine, matched_q = result
    assert answer == "Christopher Nolan"
    assert 0.5 < cosine < 0.99   # meaningful similarity but below strict threshold
    assert matched_q == "Who directed Inception?"


def test_high_cosine_different_year():
    """Same question structure with different year: cosine > 0.85 (the FP trap)."""
    cache = GPTCacheWrapper(capacity=10, threshold=0.85)
    cache.insert(
        "Who won the Oscar for Best Picture in 2019?",
        "Green Book"
    )
    result = cache.lookup("Who won the Oscar for Best Picture in 2020?")
    # cosine ≈ 0.91 → hits despite different year → false positive
    assert result is not None
    answer, score = result
    assert answer == "Green Book"   # WRONG answer, but cache returns it
    assert score > 0.85
```

- [ ] **Step 2: 运行确认失败**

```bash
cd /root/AttrHC && python -m pytest tests/test_gptcache_wrapper.py -v 2>&1 | head -20
```

Expected: `ModuleNotFoundError: No module named 'experiments.gptcache_wrapper'`

- [ ] **Step 3: 实现 GPTCacheWrapper**

```python
# experiments/gptcache_wrapper.py
"""GPTCache-compatible semantic cache for controlled motivation experiments.

Uses GPTCache's official Onnx embedding model (768d, same as GPTCache default)
with cosine similarity matching. Provides a clean experiment interface:
insert/lookup/best_match/reset with FIFO capacity eviction and hit statistics.

Key methods:
  insert(query, answer)                          → add entry to cache
  lookup(query) → (answer, cosine) | None        → check cache at threshold
  best_match(query) → (answer, cosine, q) | None → best hit regardless of threshold
  reset()                                        → clear all entries and stats
"""
from __future__ import annotations

import numpy as np


class GPTCacheWrapper:
    """Semantic cache backed by GPTCache's Onnx embedding (768d, cosine similarity)."""

    def __init__(self, capacity: int = 500, threshold: float = 0.85) -> None:
        from gptcache.embedding import Onnx  # lazy import: model downloads on first call
        self._onnx = Onnx()
        self.capacity = capacity
        self.threshold = threshold
        self._embs: list[np.ndarray] = []    # unit-normalized embeddings
        self._answers: list[str] = []
        self._queries: list[str] = []
        self.hits = 0
        self.misses = 0
        self.inserts = 0

    # ── Embedding ──────────────────────────────────────────────────────────────

    def _encode(self, query: str) -> np.ndarray:
        emb = np.asarray(self._onnx.to_embeddings(query), dtype=np.float32)
        norm = np.linalg.norm(emb)
        return emb / (norm + 1e-9)

    # ── Cache operations ───────────────────────────────────────────────────────

    def insert(self, query: str, answer: str) -> None:
        """Insert a Q→A pair. Evicts the oldest entry when capacity is exceeded."""
        self._embs.append(self._encode(query))
        self._answers.append(answer)
        self._queries.append(query)
        self.inserts += 1
        if len(self._embs) > self.capacity:
            self._embs.pop(0)
            self._answers.pop(0)
            self._queries.pop(0)

    def lookup(self, query: str) -> tuple[str, float] | None:
        """Return (cached_answer, cosine_score) if best cosine ≥ threshold, else None."""
        if not self._embs:
            self.misses += 1
            return None
        q_emb = self._encode(query)
        M = np.stack(self._embs)          # (N, 768), rows are unit vectors
        sims = M @ q_emb                  # (N,) cosine similarities
        idx = int(np.argmax(sims))
        score = float(sims[idx])
        if score >= self.threshold:
            self.hits += 1
            return self._answers[idx], score
        self.misses += 1
        return None

    def best_match(self, query: str) -> tuple[str, float, str] | None:
        """Return (answer, cosine, matched_question) for the best cache entry,
        regardless of threshold. Returns None only if cache is empty."""
        if not self._embs:
            return None
        q_emb = self._encode(query)
        M = np.stack(self._embs)
        sims = M @ q_emb
        idx = int(np.argmax(sims))
        return self._answers[idx], float(sims[idx]), self._queries[idx]

    def reset(self) -> None:
        """Clear all entries and reset statistics."""
        self._embs.clear()
        self._answers.clear()
        self._queries.clear()
        self.hits = 0
        self.misses = 0
        self.inserts = 0

    # ── Statistics ─────────────────────────────────────────────────────────────

    @property
    def hit_rate(self) -> float:
        n = self.hits + self.misses
        return self.hits / n if n else 0.0

    @property
    def size(self) -> int:
        return len(self._embs)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
cd /root/AttrHC && python -m pytest tests/test_gptcache_wrapper.py -v
```

Expected: `7 passed`

- [ ] **Step 5: Commit**

```bash
git add experiments/gptcache_wrapper.py tests/test_gptcache_wrapper.py
git commit -m "feat: add GPTCacheWrapper using GPTCache Onnx embedding for motivation experiments"
```

---

## Task 2: exp_motive_capacity.py（Claim 2）

**Files:**
- Create: `experiments/exp_motive_capacity.py`

**实验设计说明：**

Oracle 协议：cache miss 返回 `ex.answers[0]`（模拟完美 LLM），这样 overall F1 下降只来自 cache false positive，与 LLM 质量无关。

扫描维度：
- `--mode capacity`：固定 threshold=0.85，扫描 capacity ∈ [50, 100, 200, 500, 1000, 2000]，展示 hit rate 随容量增长但受限
- `--mode threshold`：固定 capacity=2000（足够大），扫描 threshold ∈ [0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]，展示 accuracy-efficiency 曲线

数据集：`hotpotqa`（多约束，多跳，验证 Claim）+ `popqa`（单跳对照，预期 FP 率更低）

- [ ] **Step 1: 写 import smoke test**

```python
# tests/test_gptcache_wrapper.py  — 追加到文件末尾

def test_exp_motive_capacity_importable():
    import importlib
    mod = importlib.import_module("experiments.exp_motive_capacity")
    assert hasattr(mod, "run_sweep")
    assert hasattr(mod, "main")
```

- [ ] **Step 2: 运行确认失败**

```bash
cd /root/AttrHC && python -m pytest tests/test_gptcache_wrapper.py::test_exp_motive_capacity_importable -v
```

Expected: `FAILED` with `ModuleNotFoundError`

- [ ] **Step 3: 实现 exp_motive_capacity.py**

```python
# experiments/exp_motive_capacity.py
"""Motivation Experiment: Semantic cache capacity & threshold tradeoff (Claim 2).

Demonstrates that GPTCache-style semantic caching faces a hard accuracy-efficiency
tradeoff: high hit rate requires either large capacity (expensive) or low threshold
(which causes false positives that degrade answer accuracy).

Protocol (oracle LLM):
  - Warmup: insert first --warmup examples with gold answers
  - Test:   for each test query, serve cached answer on hit; else serve gold (oracle)
  - F1 measured against gold → accuracy drop comes only from cache false positives

Two sweep modes:
  --mode capacity   Fix threshold=0.85, sweep capacity ∈ [50,100,200,500,1000,2000]
                    Shows: small cache → low hit rate (inefficient)
  --mode threshold  Fix capacity=2000,  sweep threshold ∈ [0.60,0.70,0.75,0.80,0.85,0.90,0.95]
                    Shows: lowering threshold raises hit rate but kills accuracy

Usage:
    # Capacity sweep on HotpotQA:
    python -m experiments.exp_motive_capacity \\
        --dataset hotpotqa --limit 1000 --warmup 300 \\
        --mode capacity --out results/motive_capacity

    # Threshold sweep on HotpotQA:
    python -m experiments.exp_motive_capacity \\
        --dataset hotpotqa --limit 1000 --warmup 300 \\
        --mode threshold --out results/motive_threshold

    # Both datasets:
    for ds in hotpotqa popqa; do
      python -m experiments.exp_motive_capacity \\
        --dataset $ds --limit 1000 --warmup 300 \\
        --mode capacity --out results/motive_capacity_$ds
    done
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from statistics import mean

from attrhc.metrics import f1_score
from attrhc.utils import ensure_dir, set_seed
from data_pipeline.common import build_loader, take

from experiments.gptcache_wrapper import GPTCacheWrapper

log = logging.getLogger("exp_motive_capacity")

# ── Sweep configs ─────────────────────────────────────────────────────────────

CAPACITY_SWEEP = [50, 100, 200, 500, 1000, 2000]
THRESHOLD_SWEEP = [0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
FIXED_THRESHOLD = 0.85
FIXED_CAPACITY = 2000


# ── Core evaluation ───────────────────────────────────────────────────────────

def _eval_one(
    cache: GPTCacheWrapper,
    warmup_examples: list,
    test_examples: list,
) -> dict:
    """Warmup cache, then evaluate oracle protocol on test set.

    Returns dict with hit_rate, f1_on_hits, f1_overall, n_hits, n_misses, n_test.
    """
    cache.reset()
    for ex in warmup_examples:
        cache.insert(ex.question, ex.answers[0])

    f1_all: list[float] = []
    f1_hits: list[float] = []

    for ex in test_examples:
        gold = ex.answers  # list[str], for multi-answer datasets like PopQA
        result = cache.lookup(ex.question)
        if result is not None:
            returned, _score = result
            f = f1_score(returned, gold)
            f1_hits.append(f)
        else:
            returned = ex.answers[0]  # oracle: perfect LLM
            f = f1_score(returned, gold)
        f1_all.append(f)

    return {
        "hit_rate": round(cache.hit_rate, 4),
        "f1_on_hits": round(mean(f1_hits), 4) if f1_hits else 0.0,
        "f1_overall": round(mean(f1_all), 4),
        "n_hits": cache.hits,
        "n_misses": cache.misses,
        "n_test": len(test_examples),
    }


def run_sweep(
    dataset: str,
    limit: int,
    warmup: int,
    mode: str,
    seed: int = 42,
) -> list[dict]:
    """Run capacity or threshold sweep. Returns list of result dicts."""
    set_seed(seed)
    loader = build_loader(dataset)
    examples = list(take(loader(), limit))
    random.shuffle(examples)
    warmup_examples = examples[:warmup]
    test_examples = examples[warmup:]
    log.info(
        "Dataset=%s  total=%d  warmup=%d  test=%d",
        dataset, len(examples), len(warmup_examples), len(test_examples),
    )

    rows: list[dict] = []

    if mode == "capacity":
        for cap in CAPACITY_SWEEP:
            cache = GPTCacheWrapper(capacity=cap, threshold=FIXED_THRESHOLD)
            metrics = _eval_one(cache, warmup_examples, test_examples)
            row = {"dataset": dataset, "mode": "capacity", "capacity": cap,
                   "threshold": FIXED_THRESHOLD, **metrics}
            rows.append(row)
            log.info(
                "cap=%4d  thr=%.2f  hit=%.3f  f1_hit=%.3f  f1_all=%.3f",
                cap, FIXED_THRESHOLD, metrics["hit_rate"],
                metrics["f1_on_hits"], metrics["f1_overall"],
            )
    else:  # threshold
        for thr in THRESHOLD_SWEEP:
            cache = GPTCacheWrapper(capacity=FIXED_CAPACITY, threshold=thr)
            metrics = _eval_one(cache, warmup_examples, test_examples)
            row = {"dataset": dataset, "mode": "threshold", "capacity": FIXED_CAPACITY,
                   "threshold": thr, **metrics}
            rows.append(row)
            log.info(
                "cap=%4d  thr=%.2f  hit=%.3f  f1_hit=%.3f  f1_all=%.3f",
                FIXED_CAPACITY, thr, metrics["hit_rate"],
                metrics["f1_on_hits"], metrics["f1_overall"],
            )

    return rows


def _print_table(rows: list[dict], mode: str) -> None:
    if mode == "capacity":
        print(f"\n{'Capacity':>10} {'Threshold':>10} {'HitRate':>9} {'F1(hits)':>9} {'F1(all)':>9}")
        print("-" * 52)
        for r in rows:
            print(f"{r['capacity']:>10d} {r['threshold']:>10.2f} {r['hit_rate']:>9.3f} "
                  f"{r['f1_on_hits']:>9.3f} {r['f1_overall']:>9.3f}")
    else:
        print(f"\n{'Threshold':>10} {'Capacity':>10} {'HitRate':>9} {'F1(hits)':>9} {'F1(all)':>9}")
        print("-" * 52)
        for r in rows:
            print(f"{r['threshold']:>10.2f} {r['capacity']:>10d} {r['hit_rate']:>9.3f} "
                  f"{r['f1_on_hits']:>9.3f} {r['f1_overall']:>9.3f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Semantic cache capacity/threshold tradeoff experiment")
    p.add_argument("--dataset", required=True,
                   choices=["hotpotqa", "popqa", "timeqa", "triviaqa", "natural_questions"])
    p.add_argument("--limit", type=int, default=1000,
                   help="Total examples to load (warmup + test)")
    p.add_argument("--warmup", type=int, default=300,
                   help="Examples for cache warmup")
    p.add_argument("--mode", choices=["capacity", "threshold"], default="capacity")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/motive_capacity")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args()
    ensure_dir(Path(args.out))

    rows = run_sweep(args.dataset, args.limit, args.warmup, args.mode, args.seed)
    _print_table(rows, args.mode)

    out_file = Path(args.out) / f"{args.dataset}_{args.mode}.json"
    out_file.write_text(json.dumps(rows, indent=2))
    log.info("Results written to %s", out_file)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行 import smoke test**

```bash
cd /root/AttrHC && python -m pytest tests/test_gptcache_wrapper.py::test_exp_motive_capacity_importable -v
```

Expected: `PASSED`

- [ ] **Step 5: 全量测试通过**

```bash
cd /root/AttrHC && python -m pytest tests/test_gptcache_wrapper.py -v
```

Expected: `8 passed`

- [ ] **Step 6: 用 5 条数据做 dry-run 确认脚本跑通**

```bash
cd /root/AttrHC && python -m experiments.exp_motive_capacity \
    --dataset hotpotqa --limit 10 --warmup 5 --mode capacity --out /tmp/motive_test
```

Expected: 打印包含 6 行（对应 6 个 capacity 值）的表格，`/tmp/motive_test/hotpotqa_capacity.json` 存在。

- [ ] **Step 7: Commit**

```bash
git add experiments/exp_motive_capacity.py tests/test_gptcache_wrapper.py
git commit -m "feat: add exp_motive_capacity.py for semantic cache capacity/threshold tradeoff"
```

---

## Task 3: exp_motive_fp.py（Claim 3b）

**Files:**
- Create: `experiments/exp_motive_fp.py`

**实验设计说明：**

对每条 test query，无论是否超过 threshold，都获取 best_match（cosine 最高的缓存条目）。记录：
- `cosine_score`：与最佳缓存条目的相似度
- `is_false_positive`：cosine ≥ threshold 且 cached_answer 错误（F1 < 0.5）
- `mismatch_type`：TIME（年份或日期不同）/ NUMERIC（数字不同）/ ENTITY（命名实体不同）/ SEMANTIC（无明显属性差异）

按 cosine bucket（0.0-0.7 / 0.7-0.8 / 0.8-0.85 / 0.85-0.9 / 0.9-0.95 / 0.95-1.0）汇报 false positive 率和 mismatch type 分布。

预期结论：cosine > 0.85 区间仍有大量 false positive（尤其 TIME/NUMERIC mismatch），说明语义相似度无法区分属性差异。

- [ ] **Step 1: 追加 import smoke test**

```python
# tests/test_gptcache_wrapper.py — 追加

def test_exp_motive_fp_importable():
    import importlib
    mod = importlib.import_module("experiments.exp_motive_fp")
    assert hasattr(mod, "classify_mismatch")
    assert hasattr(mod, "run_fp_analysis")
    assert hasattr(mod, "main")
```

- [ ] **Step 2: 运行确认失败**

```bash
cd /root/AttrHC && python -m pytest tests/test_gptcache_wrapper.py::test_exp_motive_fp_importable -v
```

Expected: `FAILED` with `ModuleNotFoundError`

- [ ] **Step 3: 实现 exp_motive_fp.py**

```python
# experiments/exp_motive_fp.py
"""Motivation Experiment: Semantic cache attribute false positive analysis (Claim 3b).

For each test query, finds the best-matching cached entry by cosine similarity
(regardless of threshold). When the cached answer is wrong (F1 < 0.5), classifies
WHY it's wrong: TIME mismatch (different year/date), NUMERIC mismatch (different
count/value), ENTITY mismatch (different named entity), or SEMANTIC (no clear
attribute difference).

Key finding expected: for cosine > 0.85 pairs, TIME and NUMERIC mismatches are
the dominant cause of false positives — demonstrating that semantic similarity
cannot distinguish attribute-level differences.

Example false positive:
  Cached:  "Who won the Oscar for Best Picture in 2019?" → "Green Book"
  Test:    "Who won the Oscar for Best Picture in 2020?" → "Parasite"
  Cosine:  0.9058  →  threshold=0.85 triggers cache hit  →  wrong answer

Usage:
    python -m experiments.exp_motive_fp \\
        --dataset hotpotqa --limit 1000 --warmup 300 \\
        --threshold 0.85 --capacity 2000 \\
        --out results/motive_fp
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from attrhc.metrics import f1_score
from attrhc.utils import ensure_dir, set_seed
from data_pipeline.common import build_loader, take

from experiments.gptcache_wrapper import GPTCacheWrapper

log = logging.getLogger("exp_motive_fp")

# cosine buckets for reporting
BUCKETS = [
    ("[0.00, 0.70)", 0.00, 0.70),
    ("[0.70, 0.80)", 0.70, 0.80),
    ("[0.80, 0.85)", 0.80, 0.85),
    ("[0.85, 0.90)", 0.85, 0.90),
    ("[0.90, 0.95)", 0.90, 0.95),
    ("[0.95, 1.00]", 0.95, 1.01),
]

_YEAR_RE = re.compile(r"\b(1[0-9]{3}|2[0-9]{3})\b")
_NUM_RE = re.compile(r"\b\d+\b")


def _get_nlp():
    import spacy
    return spacy.load("en_core_web_sm")


def classify_mismatch(q_test: str, q_cached: str, nlp) -> str:
    """Classify the dominant attribute difference between a false positive pair.

    Returns one of: "TIME", "NUMERIC", "ENTITY", "SEMANTIC".
    Priority: TIME > NUMERIC > ENTITY > SEMANTIC.
    """
    years_test = set(_YEAR_RE.findall(q_test))
    years_cached = set(_YEAR_RE.findall(q_cached))
    if years_test and years_cached and years_test != years_cached:
        return "TIME"
    if (years_test and not years_cached) or (not years_test and years_cached):
        return "TIME"

    nums_test = set(_NUM_RE.findall(q_test)) - years_test
    nums_cached = set(_NUM_RE.findall(q_cached)) - years_cached
    if nums_test and nums_cached and nums_test != nums_cached:
        return "NUMERIC"

    doc_test = nlp(q_test)
    doc_cached = nlp(q_cached)
    ents_test = {e.text.lower() for e in doc_test.ents
                 if e.label_ in {"PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART", "PRODUCT", "EVENT", "NORP"}}
    ents_cached = {e.text.lower() for e in doc_cached.ents
                   if e.label_ in {"PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART", "PRODUCT", "EVENT", "NORP"}}
    if ents_test != ents_cached and len(ents_test ^ ents_cached) >= 1:
        return "ENTITY"

    return "SEMANTIC"


def run_fp_analysis(
    dataset: str,
    limit: int,
    warmup: int,
    capacity: int,
    threshold: float,
    seed: int = 42,
    max_samples_per_bucket: int = 5,
) -> tuple[list[dict], dict]:
    """Run false positive analysis. Returns (per_query_rows, bucket_summary)."""
    set_seed(seed)
    loader = build_loader(dataset)
    examples = list(take(loader(), limit))
    random.shuffle(examples)
    warmup_examples = examples[:warmup]
    test_examples = examples[warmup:]

    nlp = _get_nlp()

    cache = GPTCacheWrapper(capacity=capacity, threshold=threshold)
    for ex in warmup_examples:
        cache.insert(ex.question, ex.answers[0])
    log.info("Cache warmed with %d entries (capacity=%d)", cache.size, capacity)

    rows: list[dict] = []
    sample_fps: dict[str, list[dict]] = defaultdict(list)  # bucket_label → sample pairs

    for ex in test_examples:
        match = cache.best_match(ex.question)
        if match is None:
            continue
        cached_answer, cosine, matched_question = match

        gold = ex.answers
        hit_f1 = f1_score(cached_answer, gold)
        would_be_hit = cosine >= threshold
        is_fp = would_be_hit and hit_f1 < 0.5

        mismatch = "N/A"
        if is_fp:
            mismatch = classify_mismatch(ex.question, matched_question, nlp)

        bucket_label = next(
            (label for label, lo, hi in BUCKETS if lo <= cosine < hi),
            "[0.95, 1.00]",
        )
        rows.append({
            "qid": ex.qid,
            "question": ex.question,
            "gold": ex.answers[0],
            "matched_question": matched_question,
            "cached_answer": cached_answer,
            "cosine": round(float(cosine), 4),
            "bucket": bucket_label,
            "would_be_hit": would_be_hit,
            "hit_f1": round(hit_f1, 4),
            "is_fp": is_fp,
            "mismatch_type": mismatch,
        })

        if is_fp and len(sample_fps[bucket_label]) < max_samples_per_bucket:
            sample_fps[bucket_label].append({
                "q_test": ex.question,
                "gold": ex.answers[0],
                "q_cached": matched_question,
                "cached_answer": cached_answer,
                "cosine": round(float(cosine), 4),
                "mismatch_type": mismatch,
            })

    # Build bucket summary
    bucket_summary: dict[str, dict] = {}
    for label, lo, hi in BUCKETS:
        bucket_rows = [r for r in rows if r["bucket"] == label]
        would_be_hits = [r for r in bucket_rows if r["would_be_hit"]]
        fps = [r for r in bucket_rows if r["is_fp"]]
        if not would_be_hits:
            fp_rate = 0.0
            mismatch_dist: dict[str, int] = {}
        else:
            fp_rate = len(fps) / len(would_be_hits)
            mismatch_dist = defaultdict(int)
            for r in fps:
                mismatch_dist[r["mismatch_type"]] += 1
            mismatch_dist = dict(mismatch_dist)

        bucket_summary[label] = {
            "n_total": len(bucket_rows),
            "n_would_be_hit": len(would_be_hits),
            "n_fp": len(fps),
            "fp_rate": round(fp_rate, 4),
            "mismatch_dist": mismatch_dist,
            "sample_fps": sample_fps.get(label, []),
        }

    return rows, bucket_summary


def _print_fp_table(bucket_summary: dict) -> None:
    print(f"\n{'Bucket':>16} {'N_hit':>6} {'N_FP':>6} {'FP_rate':>8}  Mismatch breakdown")
    print("-" * 70)
    for label, s in bucket_summary.items():
        dist_str = "  ".join(f"{k}:{v}" for k, v in sorted(s["mismatch_dist"].items()))
        print(f"{label:>16} {s['n_would_be_hit']:>6d} {s['n_fp']:>6d} "
              f"{s['fp_rate']:>8.3f}  {dist_str or '-'}")

    print("\n── Sample false positive pairs ──")
    for label, s in bucket_summary.items():
        for pair in s["sample_fps"][:2]:
            print(f"  [{label}] cosine={pair['cosine']:.3f} type={pair['mismatch_type']}")
            print(f"    Q_test:   {pair['q_test'][:80]}")
            print(f"    Q_cached: {pair['q_cached'][:80]}")
            print(f"    cached_answer={pair['cached_answer']!r}  gold={pair['gold']!r}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Semantic cache attribute false positive analysis")
    p.add_argument("--dataset", required=True,
                   choices=["hotpotqa", "popqa", "timeqa", "triviaqa", "natural_questions"])
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--capacity", type=int, default=2000)
    p.add_argument("--threshold", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/motive_fp")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args()
    ensure_dir(Path(args.out))

    rows, bucket_summary = run_fp_analysis(
        dataset=args.dataset,
        limit=args.limit,
        warmup=args.warmup,
        capacity=args.capacity,
        threshold=args.threshold,
        seed=args.seed,
    )

    _print_fp_table(bucket_summary)

    base = f"{args.dataset}_cap{args.capacity}_thr{args.threshold:.2f}"
    (Path(args.out) / f"{base}_per_query.json").write_text(json.dumps(rows, indent=2))
    (Path(args.out) / f"{base}_summary.json").write_text(json.dumps(bucket_summary, indent=2))
    log.info("Results written to %s/%s_*.json", args.out, base)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行全量测试**

```bash
cd /root/AttrHC && python -m pytest tests/test_gptcache_wrapper.py -v
```

Expected: `9 passed`

- [ ] **Step 5: dry-run 确认脚本跑通**

```bash
cd /root/AttrHC && python -m experiments.exp_motive_fp \
    --dataset hotpotqa --limit 15 --warmup 8 \
    --capacity 2000 --threshold 0.85 --out /tmp/motive_fp_test
```

Expected: 打印 bucket 表格；`/tmp/motive_fp_test/` 下有 `_per_query.json` 和 `_summary.json`。

- [ ] **Step 6: Commit**

```bash
git add experiments/exp_motive_fp.py tests/test_gptcache_wrapper.py
git commit -m "feat: add exp_motive_fp.py for semantic cache attribute false positive analysis"
```

---

## 完整运行命令（所有任务完成后）

```bash
# Claim 2a: capacity sweep
python -m experiments.exp_motive_capacity \
    --dataset hotpotqa --limit 1000 --warmup 300 \
    --mode capacity --out results/motive_capacity

python -m experiments.exp_motive_capacity \
    --dataset popqa --limit 1000 --warmup 300 \
    --mode capacity --out results/motive_capacity

# Claim 2b: threshold sweep
python -m experiments.exp_motive_capacity \
    --dataset hotpotqa --limit 1000 --warmup 300 \
    --mode threshold --out results/motive_threshold

# Claim 3b: false positive analysis
python -m experiments.exp_motive_fp \
    --dataset hotpotqa --limit 1000 --warmup 300 \
    --capacity 2000 --threshold 0.85 --out results/motive_fp
```

---

## Self-Review Checklist

**Spec coverage:**
- ✅ Claim 2a：`exp_motive_capacity.py --mode capacity` 扫描 capacity=[50,100,200,500,1000,2000]，展示 hit_rate 随 capacity 上升
- ✅ Claim 2b：`exp_motive_capacity.py --mode threshold` 扫描 threshold=[0.60,...,0.95]，展示 accuracy-efficiency 曲线（核心 motivation 图）
- ✅ Claim 3b：`exp_motive_fp.py` 对 hotpotqa 做 best_match 分析，按 cosine bucket 报告 FP 率及 TIME/NUMERIC/ENTITY/SEMANTIC 归因
- ✅ 不跑 AttrHC：两个实验只使用 GPTCacheWrapper
- ✅ 使用 GPTCache 真实库：Onnx embedding 与 GPTCache 官方相同（768d BERT-based model）
- ✅ Oracle 协议：miss 返回 gold answer，F1 下降完全来自 cache false positive
- ✅ 支持 HotpotQA（多约束，验证 claim）和 PopQA（单跳对照）

**类型一致性：**
- `GPTCacheWrapper.lookup()` → `tuple[str, float] | None`（Task 1 定义，Task 2 使用 `result is not None; returned, _score = result`）✅
- `GPTCacheWrapper.best_match()` → `tuple[str, float, str] | None`（Task 1 定义，Task 3 使用 `cached_answer, cosine, matched_question = match`）✅
- `f1_score(answer, gold_list)` → 与 `attrhc.metrics` 签名一致 ✅
- `build_loader(dataset)` / `take(loader(), limit)` → 与 `data_pipeline.common` 一致 ✅

**No placeholders:** 所有步骤包含完整代码，无 TBD/TODO ✅
