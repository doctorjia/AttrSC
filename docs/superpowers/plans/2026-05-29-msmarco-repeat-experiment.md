# MS MARCO Repeat Subset: Paraphrase Generation + Cache Experiment Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a "MS MARCO Repeat" subset (100 original questions × 400 paraphrases) and run 6-config cache on/off comparison experiments to demonstrate semantic cache value with repeated semantically-equivalent queries.

**Architecture:** Two scripts: (1) a one-shot paraphrase generator that calls gpt-4.1-mini in batches of 20 and saves all 40,000 paraphrases to a JSONL file; (2) an experiment runner that reuses the existing 6-config infrastructure from `exp_msmarco_cache_comparison.py`, seeding caches with original 100 questions and testing with a configurable sample of paraphrases.

**Tech Stack:** Python 3.11, OpenAI SDK (`gpt-4.1-mini`), existing `experiments/common.py` + `gptcache_wrapper.py` + `baselines/cachecraft/` infrastructure, `data_pipeline.common.QAExample`.

---

## File Structure

| File | Role |
|------|------|
| `experiments/gen_msmarco_repeat.py` | **NEW** — Paraphrase generation script. Reads first 100 MS MARCO questions, generates 400 paraphrases each via LLM (20 per call × 20 calls), writes `cache/msmarco_repeat_100x400.jsonl`. Resumable: skips questions already generated. |
| `experiments/exp_msmarco_repeat.py` | **NEW** — Experiment runner. Loads `cache/msmarco_repeat_100x400.jsonl`, seeds caches with original 100, tests with paraphrases, runs 6 configs, writes results to `results/exp_msmarco_repeat/`. |
| `cache/msmarco_repeat_100x400.jsonl` | **GENERATED** — One JSON line per paraphrase. |
| `results/exp_msmarco_repeat/` | **GENERATED** — Per-query JSONL + summary.json per run. |

---

## Saved Paraphrase Format

Each line in `cache/msmarco_repeat_100x400.jsonl`:

```json
{
  "original_qid": "1102432",
  "original_question": ". what is a corporation?",
  "answers": ["A corporation is a company..."],
  "para_idx": 0,
  "paraphrase": "Can you explain what a corporation is?"
}
```

`para_idx` runs from 0 to 399 for each `original_qid`. Questions already in the file are never re-generated.

---

## Task 1: Paraphrase Generation Script

**Files:**
- Create: `experiments/gen_msmarco_repeat.py`

This script generates all paraphrases and saves them to disk. It is designed to be **resumable**: on restart it reads existing lines from the output file and skips already-completed `(original_qid, batch_idx)` pairs.

- [ ] **Step 1: Create `experiments/gen_msmarco_repeat.py`**

```python
"""Generate 400 paraphrases per question for the first 100 MS MARCO questions.

Saves to cache/msmarco_repeat_100x400.jsonl.
Resumable: on restart, skips questions whose paraphrases are already on disk.

Usage:
    python -m experiments.gen_msmarco_repeat \\
        --backend openai_compat --model gpt-4.1-mini \\
        --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --n-questions 100 --n-paraphrases 400 --batch-size 20 \\
        --out cache/msmarco_repeat_100x400.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from attrhc.llm.openai_compat import OpenAICompat
from attrhc.utils import ensure_dir
from data_pipeline.common import build_loader, take

log = logging.getLogger("gen_msmarco_repeat")

_PARA_SYSTEM = (
    "You are a question paraphrasing assistant. "
    "Rewrite the given question in different words while preserving its exact meaning. "
    "Output ONLY the paraphrased questions, one per line, with no numbering, bullets, or extra text."
)

_PARA_TMPL = """\
Original question: {question}

Write {n} different paraphrases of this question. Each paraphrase must ask for the same information.
Output exactly {n} lines, one paraphrase per line, no numbering or bullets."""


def _generate_batch(llm: OpenAICompat, question: str, n: int) -> list[str]:
    """Generate n paraphrases in one LLM call. Returns list of stripped non-empty strings."""
    prompt = _PARA_TMPL.format(question=question, n=n)
    resp = llm.generate(prompt, system=_PARA_SYSTEM, temperature=0.9, max_new_tokens=n * 30)
    lines = [ln.strip() for ln in resp.text.strip().splitlines() if ln.strip()]
    return lines[:n]  # cap at n in case model outputs more


def _load_existing(path: Path) -> dict[str, set[int]]:
    """Returns {original_qid: set_of_para_indices} already written to disk."""
    done: dict[str, set[int]] = {}
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            try:
                obj = json.loads(line)
                qid = obj["original_qid"]
                done.setdefault(qid, set()).add(obj["para_idx"])
            except Exception:
                continue
    return done


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate MS MARCO paraphrase subset")
    p.add_argument("--n-questions",   type=int, default=100)
    p.add_argument("--n-paraphrases", type=int, default=400)
    p.add_argument("--batch-size",    type=int, default=20,
                   help="Paraphrases per LLM call (default 20)")
    p.add_argument("--split",         default="validation")
    p.add_argument("--out",           default="cache/msmarco_repeat_100x400.jsonl")

    p.add_argument("--backend",     default="openai_compat")
    p.add_argument("--model",       default="gpt-4.1-mini")
    p.add_argument("--base-url",    default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    out_path = Path(args.out)
    ensure_dir(out_path.parent)

    llm = OpenAICompat(
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        temperature=0.9,
        max_new_tokens=args.batch_size * 30,
    )

    loader = build_loader("msmarco")
    questions = take(loader(split=args.split), args.n_questions)
    log.info("Loaded %d MS MARCO questions", len(questions))

    # Load already-generated paraphrases (for resumption)
    done = _load_existing(out_path)
    total_existing = sum(len(v) for v in done.values())
    log.info("Already on disk: %d paraphrases across %d questions", total_existing, len(done))

    n_batches = args.n_paraphrases // args.batch_size
    target = args.n_paraphrases

    with out_path.open("a") as fout:
        for q_idx, ex in enumerate(questions):
            already_done = done.get(ex.qid, set())
            if len(already_done) >= target:
                log.info("[%d/%d] %s — already complete (%d paraphrases)",
                         q_idx + 1, len(questions), ex.qid, len(already_done))
                continue

            log.info("[%d/%d] Generating paraphrases for: %s",
                     q_idx + 1, len(questions), ex.question[:70])

            para_idx = 0
            for batch_i in range(n_batches):
                # Check how many we still need
                n_this_batch = min(args.batch_size, target - para_idx)
                if n_this_batch <= 0:
                    break

                # Skip batch if all indices in this batch are already done
                batch_indices = set(range(para_idx, para_idx + n_this_batch))
                if batch_indices.issubset(already_done):
                    para_idx += n_this_batch
                    continue

                paraphrases = []
                for attempt in range(3):
                    try:
                        paraphrases = _generate_batch(llm, ex.question, n_this_batch)
                        break
                    except Exception as exc:
                        log.warning("Attempt %d failed: %s", attempt + 1, exc)
                        time.sleep(2 ** attempt)

                for j, para in enumerate(paraphrases):
                    idx = para_idx + j
                    if idx in already_done:
                        continue
                    record = {
                        "original_qid": ex.qid,
                        "original_question": ex.question,
                        "answers": ex.answers,
                        "para_idx": idx,
                        "paraphrase": para,
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")

                para_idx += n_this_batch
                fout.flush()

            total_for_q = len(already_done) + para_idx
            log.info("  → %d paraphrases written (total for this question: %d)",
                     para_idx, total_for_q)

    # Final count
    done2 = _load_existing(out_path)
    total = sum(len(v) for v in done2.values())
    log.info("Done. %s contains %d paraphrases across %d questions.",
             out_path, total, len(done2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Quick smoke-test (generate 3 paraphrases for 1 question, dry-run)**

```bash
python -m experiments.gen_msmarco_repeat \
    --n-questions 1 --n-paraphrases 3 --batch-size 3 \
    --backend openai_compat --model gpt-4.1-mini \
    --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \
    --out /tmp/test_paraphrase_smoke.jsonl
```

Expected output (last few lines):
```
INFO gen_msmarco_repeat INFO [1/1] Generating paraphrases for: ...
INFO gen_msmarco_repeat INFO   → 3 paraphrases written ...
INFO gen_msmarco_repeat INFO Done. /tmp/test_paraphrase_smoke.jsonl contains 3 paraphrases across 1 questions.
```

Verify content:
```bash
cat /tmp/test_paraphrase_smoke.jsonl
```

Expected: 3 JSON lines, each with `original_qid`, `paraphrase`, `para_idx` 0/1/2.

- [ ] **Step 3: Run full paraphrase generation with nohup**

```bash
mkdir -p logs && \
nohup bash -c '
cd /root/AttrHC
export OPENAI_API_KEY="'"$OPENAI_API_KEY"'"
python -m experiments.gen_msmarco_repeat \
    --n-questions 100 --n-paraphrases 400 --batch-size 20 \
    --backend openai_compat --model gpt-4.1-mini \
    --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \
    --out cache/msmarco_repeat_100x400.jsonl
' > logs/gen_msmarco_repeat.log 2>&1 &
echo "PID: $!"
```

Monitor progress:
```bash
tail -f logs/gen_msmarco_repeat.log | grep -E "INFO|WARNING|ERROR"
# Also: count lines generated so far
wc -l cache/msmarco_repeat_100x400.jsonl
```

Expected duration: ~100 questions × 20 batches × 1s/call = ~33 minutes.

- [ ] **Step 4: Verify output completeness**

```bash
python3 -c "
import json
from collections import Counter
with open('cache/msmarco_repeat_100x400.jsonl') as f:
    rows = [json.loads(l) for l in f]
by_qid = Counter(r['original_qid'] for r in rows)
print(f'Total paraphrases: {len(rows)}')
print(f'Questions covered: {len(by_qid)}')
print(f'Min per question: {min(by_qid.values())}')
print(f'Max per question: {max(by_qid.values())}')
incomplete = [(qid, n) for qid, n in by_qid.items() if n < 400]
if incomplete:
    print(f'Incomplete: {incomplete[:5]}')
else:
    print('All 100 questions have 400 paraphrases. Ready for experiment.')
"
```

Expected:
```
Total paraphrases: 40000
Questions covered: 100
Min per question: 400
Max per question: 400
All 100 questions have 400 paraphrases. Ready for experiment.
```

- [ ] **Step 5: Commit**

```bash
git add experiments/gen_msmarco_repeat.py
git commit -m "feat: gen_msmarco_repeat — LLM-based paraphrase generator for MS MARCO Repeat subset"
```

---

## Task 2: Experiment Runner Script

**Files:**
- Create: `experiments/exp_msmarco_repeat.py`

**Experimental design:**
- **Warmup**: original 100 questions injected into AttrHC cache + GPTCache (same as before)
- **Test**: N paraphrases per question, default `--n-test-per-question 20` = 2000 queries
  - These are semantically equivalent to their original → cache should hit
- **ContentDB**: seeded from contexts of the original 100 questions only (no enrichment overhead; `enrich_docs=False`)
- **6 configs**: same as `exp_msmarco_cache_comparison.py` (`gptcache_off/on`, `cachecraft_off/on`, `attrhc_off/on`)
- **Key new metric**: `per_question_hit_rate` — fraction of test paraphrases that hit cache, averaged over 100 original questions

- [ ] **Step 1: Create `experiments/exp_msmarco_repeat.py`**

```python
"""Experiment: cache on/off comparison on the MS MARCO Repeat paraphrase subset.

Warmup  : original 100 MS MARCO questions (direct-inject gold answers).
Test    : N paraphrases per question (default 20 → 2000 total test queries).
          Paraphrases are semantically equivalent to warmup questions, so
          semantic caches (GPTCache, AttrHC) should achieve high hit rates.

Six configs compared (same structure as exp_msmarco_cache_comparison):
  gptcache_off    — Dense cosine RAG, no cache
  gptcache_on     — GPTCache semantic cache + RAG on miss
  cachecraft_off  — RAG, natural chunk order
  cachecraft_on   — RAG, canonical chunk order (CacheCraft)
  attrhc_off      — Pareto skyline RAG, no cache
  attrhc_on       — AttrHC two-tier cache + skyline RAG on miss

Usage:
    python -m experiments.exp_msmarco_repeat \\
        --paraphrase-file cache/msmarco_repeat_100x400.jsonl \\
        --n-test-per-question 20 \\
        --backend openai_compat --model gpt-4.1-mini \\
        --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --encoder-type openai --embedding-model text-embedding-3-small \\
        --embedding-api-key-env OPENAI_API_KEY \\
        --db-cache cache/msmarco_enriched.pkl \\
        --out results/exp_msmarco_repeat
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.metrics import exact_match, f1_score
from attrhc.rag.pipeline import CacheMode
from attrhc.rag.prompts import GEN_SYSTEM, GEN_USER_TMPL
from attrhc.retrieval import DenseRetriever
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from data_pipeline.common import QAExample, build_loader, take
from experiments.common import (
    build_pipeline,
    direct_inject_warmup,
    seed_db_from_examples,
)
from experiments.gptcache_wrapper import GPTCacheWrapper
from baselines.cachecraft.chunk_cache import ChunkCache
from baselines.cachecraft.pipeline import CacheCraftRAGPipeline

log = logging.getLogger("exp_msmarco_repeat")


# ── Data loading ──────────────────────────────────────────────────────────────

def load_repeat_dataset(
    paraphrase_file: str,
    n_test_per_question: int,
) -> tuple[list[QAExample], list[QAExample]]:
    """Load original questions and sampled paraphrase test set.

    Returns:
        (original_examples, test_examples)
        original_examples: 100 QAExample objects (one per original question)
        test_examples:     n_test_per_question × 100 QAExample objects
    """
    # Group paraphrases by original question
    groups: dict[str, dict] = {}  # original_qid → {"question": str, "answers": list, "paraphrases": list}
    with open(paraphrase_file) as f:
        for line in f:
            try:
                obj = json.loads(line)
                qid = obj["original_qid"]
                if qid not in groups:
                    groups[qid] = {
                        "question": obj["original_question"],
                        "answers": obj["answers"],
                        "paraphrases": [],
                    }
                groups[qid]["paraphrases"].append((obj["para_idx"], obj["paraphrase"]))
            except Exception:
                continue

    original_examples: list[QAExample] = []
    test_examples: list[QAExample] = []

    for qid, data in groups.items():
        # Original question as QAExample
        original_examples.append(QAExample(
            qid=qid,
            question=data["question"],
            answers=data["answers"],
        ))
        # Sort paraphrases by idx, take first n_test_per_question
        sorted_paras = sorted(data["paraphrases"], key=lambda x: x[0])
        for idx, para_text in sorted_paras[:n_test_per_question]:
            test_examples.append(QAExample(
                qid=f"{qid}_para{idx}",
                question=para_text,
                answers=data["answers"],
                meta={"original_qid": qid, "para_idx": idx},
            ))

    return original_examples, test_examples


# ── Evaluation helpers (identical to exp_msmarco_cache_comparison) ────────────

def _percentile(vals: list[float], p: int) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = max(0, int(len(s) * p / 100) - 1)
    return round(s[idx], 1)


def _aggregate(rows: list[dict]) -> dict:
    valid = [r for r in rows if "error" not in r]
    n, nv = len(rows), len(valid)
    hits = [r for r in valid if r.get("hit", False)]
    fp = [r for r in hits if r.get("f1", 0.0) < 0.5]
    lats = [r["latency_ms"] for r in valid if "latency_ms" in r]
    # Per-question hit rate: for each original question, what fraction of its paraphrases hit?
    per_q: dict[str, list[bool]] = defaultdict(list)
    for r in valid:
        orig_qid = r.get("original_qid")
        if orig_qid:
            per_q[orig_qid].append(r.get("hit", False))
    per_q_rates = [sum(v) / len(v) for v in per_q.values() if v]
    return {
        "n": n,
        "n_valid": nv,
        "em":   round(sum(r.get("em",  0) for r in valid) / max(nv, 1), 4),
        "f1":   round(sum(r.get("f1",  0) for r in valid) / max(nv, 1), 4),
        "cache_hit_rate":         round(len(hits) / max(nv, 1), 4),
        "false_positive_rate":    round(len(fp) / max(len(hits), 1), 4) if hits else 0.0,
        "per_question_hit_rate":  round(sum(per_q_rates) / max(len(per_q_rates), 1), 4),
        "latency_p50_ms": _percentile(lats, 50),
        "latency_p95_ms": _percentile(lats, 95),
        "llm_calls": sum(1 for r in valid if r.get("llm_called", True)),
        "decomp_ms_mean":   round(sum(r.get("decomp_ms",   0) for r in valid) / max(nv, 1), 1),
        "retrieve_ms_mean": round(sum(r.get("retrieve_ms", 0) for r in valid) / max(nv, 1), 1),
        "generate_ms_mean": round(sum(r.get("generate_ms", 0) for r in valid) / max(nv, 1), 1),
    }


class GPTCacheRunner:
    def __init__(self, retriever, llm, cache: GPTCacheWrapper | None, top_k: int = 8) -> None:
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.top_k = top_k

    def run(self, query: str) -> dict:
        t0 = time.time()
        if self.cache is not None:
            cached = self.cache.lookup(query)
            if cached is not None:
                answer, score = cached
                return {"answer": answer, "state": "cache_hit", "hit": True,
                        "hit_score": round(score, 4), "latency_ms": (time.time() - t0) * 1000.0,
                        "llm_called": False, "retrieve_ms": 0.0, "generate_ms": 0.0}
        t_ret = time.time()
        docs = self.retriever.retrieve(query, top_k=self.top_k)
        retrieve_ms = (time.time() - t_ret) * 1000.0
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(docs))
        t_gen = time.time()
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"), system=GEN_SYSTEM)
        generate_ms = (time.time() - t_gen) * 1000.0
        return {"answer": resp.text.strip(), "state": "cache_miss", "hit": False,
                "hit_score": 0.0, "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": True, "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": round(generate_ms, 1)}


def evaluate_gptcache(runner: GPTCacheRunner, examples: list[QAExample], config_name: str):
    rows = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = runner.run(ex.question)
            rows.append({"qid": ex.qid, "original_qid": ex.meta.get("original_qid", ex.qid),
                         "query": ex.question, "gold": gold, "answer": res["answer"],
                         "state": res["state"], "hit": res["hit"],
                         "hit_score": res["hit_score"],
                         "em": exact_match(res["answer"], [gold]),
                         "f1": f1_score(res["answer"], [gold]),
                         "latency_ms": round(res["latency_ms"], 1),
                         "llm_called": res["llm_called"],
                         "retrieve_ms": res["retrieve_ms"], "generate_ms": res["generate_ms"]})
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    return rows, _aggregate(rows)


def evaluate_attrhc(pipeline, examples: list[QAExample], config_name: str):
    rows = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = pipeline.run(ex.question)
            is_hit = res.state == "cache_all"
            rows.append({"qid": ex.qid, "original_qid": ex.meta.get("original_qid", ex.qid),
                         "query": ex.question, "gold": gold, "answer": res.answer,
                         "state": res.state, "hit": is_hit, "hit_score": 0.0,
                         "em": exact_match(res.answer, [gold]),
                         "f1": f1_score(res.answer, [gold]),
                         "latency_ms": round(res.latency_ms, 1),
                         "llm_called": not is_hit,
                         "decomp_ms": round(res.decomp_time_ms, 1),
                         "retrieve_ms": round(res.retrieve_time_ms, 1),
                         "generate_ms": round(res.generate_time_ms, 1)})
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    return rows, _aggregate(rows)


def evaluate_cachecraft(pipeline: CacheCraftRAGPipeline, examples: list[QAExample], config_name: str):
    rows = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = pipeline.run(ex.question)
            rows.append({"qid": ex.qid, "original_qid": ex.meta.get("original_qid", ex.qid),
                         "query": ex.question, "gold": gold, "answer": res.answer,
                         "state": res.state, "hit": False, "hit_score": 0.0,
                         "em": exact_match(res.answer, [gold]),
                         "f1": f1_score(res.answer, [gold]),
                         "latency_ms": round(res.latency_ms, 1),
                         "llm_called": True,
                         "retrieve_ms": res.retrieve_ms, "generate_ms": res.generate_ms,
                         "prefix_hit_rate": res.prefix_hit_rate})
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    valid = [r for r in rows if "error" not in r]
    nv = len(valid)
    lats = [r["latency_ms"] for r in valid]
    agg = {"n": len(rows), "n_valid": nv,
           "em": round(sum(r.get("em", 0) for r in valid) / max(nv, 1), 4),
           "f1": round(sum(r.get("f1", 0) for r in valid) / max(nv, 1), 4),
           "cache_hit_rate": 0.0, "false_positive_rate": 0.0,
           "per_question_hit_rate": 0.0,
           "latency_p50_ms": _percentile(lats, 50),
           "latency_p95_ms": _percentile(lats, 95),
           "llm_calls": nv,
           "decomp_ms_mean": 0.0,
           "retrieve_ms_mean": round(sum(r.get("retrieve_ms", 0) for r in valid) / max(nv, 1), 1),
           "generate_ms_mean": round(sum(r.get("generate_ms", 0) for r in valid) / max(nv, 1), 1),
           "prefix_hit_rate_mean": round(
               sum(r.get("prefix_hit_rate", 0) for r in valid) / max(nv, 1), 4)}
    return rows, agg


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cache experiment on MS MARCO Repeat subset")
    p.add_argument("--paraphrase-file", default="cache/msmarco_repeat_100x400.jsonl")
    p.add_argument("--n-test-per-question", type=int, default=20,
                   help="Paraphrases per question used as test queries (default 20 → 2000 total)")
    p.add_argument("--capacity", type=int, default=200, help="Cache capacity (default 200, covers 100 warmup + 100 buffer)")
    p.add_argument("--top-k",   type=int, default=8)
    p.add_argument("--gptcache-threshold", type=float, default=0.85)
    p.add_argument("--omega-threshold",    type=float, default=0.70)
    p.add_argument("--hit-threshold",      type=float, default=0.87)
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--backend",     default="openai_compat")
    p.add_argument("--model",       default="gpt-4.1-mini")
    p.add_argument("--base-url",    default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--encoder-type", default="local", choices=["local", "openai"])
    p.add_argument("--text-model",   default="BAAI/bge-base-en-v1.5")
    p.add_argument("--embedding-model",       default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url",    default="https://api.openai.com/v1")
    p.add_argument("--db-cache", default=None)
    p.add_argument("--out",      default="results/exp_msmarco_repeat")
    p.add_argument("--configs", nargs="*", default=None,
                   help="Subset of configs to run")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out)
    ensure_dir(out_dir)

    # ── Load repeat dataset ──────────────────────────────────────────────────
    log.info("Loading paraphrase dataset from %s ...", args.paraphrase_file)
    original_examples, test_examples = load_repeat_dataset(
        args.paraphrase_file, args.n_test_per_question)
    log.info("Originals: %d | Test paraphrases: %d (%.1f per question)",
             len(original_examples), len(test_examples),
             len(test_examples) / max(len(original_examples), 1))

    # ── Build AttrHC pipeline ────────────────────────────────────────────────
    encoder_cfg = EncoderConfig(
        text_model=args.text_model,
        encoder_type=args.encoder_type,
        embedding_model=args.embedding_model,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
    )
    cache_cfg = CacheConfig(max_capacity=args.capacity)
    llm_cfg   = LLMConfig(backend=args.backend, model_id=args.model,
                           base_url=args.base_url, api_key_env=args.api_key_env)

    bundle = build_pipeline(encoder_cfg=encoder_cfg, cache_cfg=cache_cfg,
                             llm_cfg=llm_cfg, decomp_llm_cfg=llm_cfg, enrich_docs=True)
    bundle.pipeline.top_k = args.top_k
    bundle.pipeline.write_back = False

    # ── Seed ContentDB from original 100 question passages ──────────────────
    log.info("Seeding ContentDB from original %d questions...", len(original_examples))
    seed_db_from_examples(bundle.db, bundle.text_enc, original_examples,
                           enricher=bundle.enricher, db_cache_path=args.db_cache)
    log.info("ContentDB seeded: %d docs", len(bundle.db))

    # ── Switch to RuleBasedDecomposer + two-tier lookup ──────────────────────
    from attrhc.retrieval.attr_index import AttributeIndex
    from attrhc.decompose.rule_based import RuleBasedDecomposer

    attr_index = AttributeIndex()
    attr_index.build_from_db(bundle.db)
    log.info("AttributeIndex: %d keywords", len(attr_index))

    bundle.pipeline.decomposer = RuleBasedDecomposer(attr_index=attr_index)
    bundle.pipeline.use_two_tier_lookup = True
    bundle.pipeline.omega_threshold = args.omega_threshold
    log.info("AttrHC: RuleBasedDecomposer + two-tier lookup (omega=%.2f)", args.omega_threshold)

    # ── Warmup AttrHC: inject original 100 questions ─────────────────────────
    log.info("Warming AttrHC cache with %d original questions...", len(original_examples))
    n_injected = direct_inject_warmup(bundle.pipeline, original_examples,
                                       inject_count=len(original_examples), confidence=0.85)
    log.info("AttrHC cache: %d entries", n_injected)

    # ── Warmup GPTCache ───────────────────────────────────────────────────────
    log.info("Warming GPTCache with %d original questions...", len(original_examples))
    gptcache = GPTCacheWrapper(capacity=args.capacity, threshold=args.gptcache_threshold)
    for ex in original_examples:
        gold = ex.answers[0] if ex.answers else ""
        if gold:
            gptcache.insert(ex.question, gold)
    log.info("GPTCache: %d entries (threshold=%.2f)", gptcache.size, args.gptcache_threshold)

    # ── Build shared retriever and LLM ───────────────────────────────────────
    dense_retriever = DenseRetriever(db=bundle.db, encoder=bundle.text_enc)
    gen_llm = bundle.pipeline.gen_llm

    runner_off = GPTCacheRunner(dense_retriever, gen_llm, cache=None,     top_k=args.top_k)
    runner_on  = GPTCacheRunner(dense_retriever, gen_llm, cache=gptcache, top_k=args.top_k)

    chunk_cache = ChunkCache()
    cc_off = CacheCraftRAGPipeline(retriever=dense_retriever, llm=gen_llm,
                                    chunk_cache=chunk_cache, top_k=args.top_k,
                                    use_canonical_order=False, state_label="rag_base")
    cc_on  = CacheCraftRAGPipeline(retriever=dense_retriever, llm=gen_llm,
                                    chunk_cache=chunk_cache, top_k=args.top_k,
                                    use_canonical_order=True,  state_label="cachecraft")

    # ── Select active configs ─────────────────────────────────────────────────
    all_configs = ["gptcache_off", "gptcache_on", "cachecraft_off", "cachecraft_on",
                   "attrhc_off", "attrhc_on"]
    active = set(args.configs) if args.configs else set(all_configs)
    summary: dict[str, dict] = {}

    # ── Run experiments ───────────────────────────────────────────────────────
    if "gptcache_off" in active:
        log.info("=== Running: gptcache_off ===")
        rows, agg = evaluate_gptcache(runner_off, test_examples, "gptcache_off")
        write_jsonl(out_dir / "gptcache_off_per_query.jsonl", rows)
        summary["gptcache_off"] = agg
        log.info("gptcache_off  → EM=%.3f F1=%.3f lat_p50=%.0fms", agg["em"], agg["f1"], agg["latency_p50_ms"])

    if "gptcache_on" in active:
        log.info("=== Running: gptcache_on ===")
        rows, agg = evaluate_gptcache(runner_on, test_examples, "gptcache_on")
        write_jsonl(out_dir / "gptcache_on_per_query.jsonl", rows)
        summary["gptcache_on"] = agg
        log.info("gptcache_on   → EM=%.3f F1=%.3f hit=%.3f FP=%.3f lat_p50=%.0fms",
                 agg["em"], agg["f1"], agg["cache_hit_rate"], agg["false_positive_rate"],
                 agg["latency_p50_ms"])

    if "cachecraft_off" in active:
        log.info("=== Running: cachecraft_off ===")
        rows, agg = evaluate_cachecraft(cc_off, test_examples, "cachecraft_off")
        write_jsonl(out_dir / "cachecraft_off_per_query.jsonl", rows)
        summary["cachecraft_off"] = agg
        log.info("cachecraft_off → EM=%.3f F1=%.3f lat_p50=%.0fms", agg["em"], agg["f1"], agg["latency_p50_ms"])

    if "cachecraft_on" in active:
        log.info("=== Running: cachecraft_on ===")
        rows, agg = evaluate_cachecraft(cc_on, test_examples, "cachecraft_on")
        write_jsonl(out_dir / "cachecraft_on_per_query.jsonl", rows)
        summary["cachecraft_on"] = agg
        log.info("cachecraft_on  → EM=%.3f F1=%.3f lat_p50=%.0fms", agg["em"], agg["f1"], agg["latency_p50_ms"])

    if "attrhc_off" in active:
        log.info("=== Running: attrhc_off ===")
        bundle.pipeline.cache_mode = CacheMode.DISABLED
        bundle.pipeline.use_skyline_retrieval = True
        rows, agg = evaluate_attrhc(bundle.pipeline, test_examples, "attrhc_off")
        write_jsonl(out_dir / "attrhc_off_per_query.jsonl", rows)
        summary["attrhc_off"] = agg
        log.info("attrhc_off    → EM=%.3f F1=%.3f lat_p50=%.0fms (decomp=%.0f retrieve=%.0f gen=%.0f)",
                 agg["em"], agg["f1"], agg["latency_p50_ms"],
                 agg["decomp_ms_mean"], agg["retrieve_ms_mean"], agg["generate_ms_mean"])

    if "attrhc_on" in active:
        log.info("=== Running: attrhc_on ===")
        bundle.pipeline.cache_mode = CacheMode.ENABLED
        bundle.pipeline.use_skyline_retrieval = True
        rows, agg = evaluate_attrhc(bundle.pipeline, test_examples, "attrhc_on")
        write_jsonl(out_dir / "attrhc_on_per_query.jsonl", rows)
        summary["attrhc_on"] = agg
        log.info("attrhc_on     → EM=%.3f F1=%.3f hit=%.3f FP=%.3f lat_p50=%.0fms pq_hit=%.3f",
                 agg["em"], agg["f1"], agg["cache_hit_rate"], agg["false_positive_rate"],
                 agg["latency_p50_ms"], agg["per_question_hit_rate"])

    # ── Write + print summary ─────────────────────────────────────────────────
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("Summary → %s", summary_path)
    _print_table(summary)


def _print_table(summary: dict[str, dict]) -> None:
    order = ["gptcache_off", "gptcache_on", "cachecraft_off", "cachecraft_on",
             "attrhc_off", "attrhc_on"]
    W = 108
    print("\n" + "=" * W)
    print(f"{'Config':<18} {'EM':>6} {'F1':>6} {'HitRate':>8} {'FP-rate':>8} "
          f"{'PQ-HitR':>8} {'P50ms':>7} {'P95ms':>7} {'LLMcalls':>9}")
    print("-" * W)
    for name in order:
        if name not in summary:
            continue
        a = summary[name]
        print(f"{name:<18} {a['em']:>6.3f} {a['f1']:>6.3f} "
              f"{a.get('cache_hit_rate',0):>8.3f} {a.get('false_positive_rate',0):>8.3f} "
              f"{a.get('per_question_hit_rate',0):>8.3f} "
              f"{a['latency_p50_ms']:>7.0f} {a['latency_p95_ms']:>7.0f} "
              f"{a.get('llm_calls', a.get('n_valid',0)):>6}/{a.get('n_valid',0):<3}")
    print("=" * W)
    print("HitRate   = fraction of paraphrase queries served from cache")
    print("FP-rate   = of cache hits, fraction where F1 < 0.5")
    print("PQ-HitR   = per-question hit rate (avg fraction of paraphrases that hit per original Q)")
    print()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify the data loader works on the generated file**

```bash
python3 -c "
from experiments.exp_msmarco_repeat import load_repeat_dataset
orig, test = load_repeat_dataset('cache/msmarco_repeat_100x400.jsonl', n_test_per_question=5)
print(f'Originals: {len(orig)}')
print(f'Test:      {len(test)}')
print(f'Sample original: {orig[0].question[:60]}')
print(f'Sample test:     {test[0].question[:60]}')
print(f'Same answers?    {orig[0].answers == test[0].answers}')
print(f'original_qid:    {test[0].meta[\"original_qid\"]}')
" 2>/dev/null
```

Expected:
```
Originals: 100
Test:      500
Sample original: . what is a corporation?
Sample test:     What defines a corporation?    ← (a paraphrase)
Same answers?    True
original_qid:    1102432
```

- [ ] **Step 3: Commit**

```bash
git add experiments/exp_msmarco_repeat.py
git commit -m "feat: exp_msmarco_repeat — 6-config cache experiment on MS MARCO Repeat subset"
```

---

## Task 3: Run Paraphrase Generation (nohup)

*(Depends on: Task 1 Step 3 — generation already triggered)*

- [ ] **Step 1: Wait for generation to complete**

```bash
# Monitor progress
tail -f logs/gen_msmarco_repeat.log | grep -v httpx

# Check count periodically
watch -n 30 'wc -l cache/msmarco_repeat_100x400.jsonl 2>/dev/null || echo "not started"'
```

Expected: ~40,000 lines when complete. Takes ~30–40 minutes.

- [ ] **Step 2: Validate completeness (same as Task 1 Step 4)**

```bash
python3 -c "
import json
from collections import Counter
with open('cache/msmarco_repeat_100x400.jsonl') as f:
    rows = [json.loads(l) for l in f]
by_qid = Counter(r['original_qid'] for r in rows)
print(f'Total: {len(rows)}  |  Questions: {len(by_qid)}')
print(f'Min per Q: {min(by_qid.values())}  |  Max per Q: {max(by_qid.values())}')
"
```

Expected: `Total: 40000  |  Questions: 100  |  Min per Q: 400`

---

## Task 4: Run the Experiment (nohup)

*(Depends on: Task 3 complete — paraphrase file must exist)*

- [ ] **Step 1: Launch experiment with nohup**

```bash
mkdir -p logs && \
nohup bash -c '
cd /root/AttrHC
export OPENAI_API_KEY="'"$OPENAI_API_KEY"'"
python -m experiments.exp_msmarco_repeat \
    --paraphrase-file cache/msmarco_repeat_100x400.jsonl \
    --n-test-per-question 20 \
    --backend openai_compat --model gpt-4.1-mini \
    --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \
    --encoder-type openai --embedding-model text-embedding-3-small \
    --embedding-api-key-env OPENAI_API_KEY \
    --db-cache cache/msmarco_enriched.pkl \
    --omega-threshold 0.70 \
    --gptcache-threshold 0.85 \
    --out results/exp_msmarco_repeat
' > logs/exp_msmarco_repeat.log 2>&1 &
echo "PID: $!"
```

- [ ] **Step 2: Monitor**

```bash
tail -f logs/exp_msmarco_repeat.log | grep -E "=== Running|→ EM|Summary|ERROR"
```

Expected output sequence:
```
=== Running: gptcache_off ===
gptcache_off  → EM=... F1=... lat_p50=...ms
=== Running: gptcache_on ===
gptcache_on   → EM=... F1=... hit=0.9xx FP=0.0xx lat_p50=...ms
=== Running: cachecraft_off ===
...
=== Running: attrhc_on ===
attrhc_on     → EM=... F1=... hit=0.9xx FP=0.0xx lat_p50=...ms pq_hit=0.9xx
Summary → results/exp_msmarco_repeat/summary.json
```

Key expected behaviors for "on" configs with paraphrase test set:
- `gptcache_on`: hit rate ~0.70–0.90 (GPTCache Onnx 768d, threshold 0.85)
- `attrhc_on`: hit rate ~0.80–0.95 (two-tier with omega=0.70, semantic similarity between paraphrases and originals should be high with `text-embedding-3-small`)

- [ ] **Step 3: Read results**

```bash
python3 -c "
import json
with open('results/exp_msmarco_repeat/summary.json') as f:
    s = json.load(f)
for config, agg in s.items():
    print(f'{config:<20} EM={agg[\"em\"]:.3f} F1={agg[\"f1\"]:.3f} '
          f'hit={agg.get(\"cache_hit_rate\",0):.3f} FP={agg.get(\"false_positive_rate\",0):.3f} '
          f'pq_hit={agg.get(\"per_question_hit_rate\",0):.3f} '
          f'p50={agg[\"latency_p50_ms\"]:.0f}ms')
"
```

---

## Expected Cost Estimate

| Step | LLM calls | Est. cost |
|------|-----------|-----------|
| Paraphrase generation | 100 × 20 = 2,000 | ~$0.40 |
| gptcache_off (2000 test, no cache) | 2,000 | ~$0.40 |
| gptcache_on (2000 test, ~15% miss) | ~300 | ~$0.06 |
| cachecraft_off/on (2000 test each) | 2 × 2,000 | ~$0.80 |
| attrhc_off (2000 test, no cache) | 2,000 | ~$0.40 |
| attrhc_on (2000 test, ~85% hit) | ~300 | ~$0.06 |
| **Total** | ~8,900 | **~$2.10** |

Estimated wall-clock time: ~3–4 hours total (including generation).
