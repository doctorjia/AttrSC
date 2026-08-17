"""Cache comparison on MS MARCO Balanced dataset.

Three-stratum test set:
  paraphrase (200)    — should hit, correct answer expected
  hard_negative (150) — same template as warmup, different entity; should miss
  novel (150)         — unrelated question; should miss

Warmup protocol: **gold injection** for all systems (no LLM generation).
  cache.insert(question, ex.answers[0])
  This decouples matching precision from LLM answer quality:
  valid hits return the exact gold string (F1 ≈ 1.0); FP = wrong entity (F1 ≈ 0).

Main systems:
  gptcache_off   — dense RAG, no cache (baseline)
  gptcache_on    — GPTCache threshold cache + RAG on miss
  vcache_static  — vCache HNSW + static threshold + RAG on miss; no online learning
  vcache_verified, gencache, category_cache, context_cache, cortex, krites
  attrsc_off, attrsc_static, attrsc_adaptive

Usage:
    python -m experiments.exp_msmarco_balanced \\
        --balanced-dir cache/ms_marco \\
        --db-cache cache/ms_marco/content_db.pkl \\
        --encoder-type local --text-model BAAI/bge-base-en-v1.5 \\
        --backend openai_compat --model gpt-4.1-mini \\
        --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --configs gptcache_on vcache_static attrsc_adaptive \\
        --out results/main_msmarco
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from attrhc.cache import AttrSC, AttrPayload, CacheEntry, LookupState
from attrhc.cache.online_learner import PerEntryOnlineLearner
from attrhc.retrieval.attr_retriever import _parse_iso_to_ts
from attrhc.cache.tier2_lookup import Tier2Result, lookup_tier2_adaptive
from attrhc.cache.online_learner_v8 import PerEntryOnlineLearnerV8
from attrhc.cache.tier2_lookup_v8 import Tier2V8Result, lookup_tier2_v8
from attrhc.cache.tier2_lookup_v5 import Tier2V5Result, lookup_tier2_v5
from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.decompose.schema import AttrType, EntitySubGoal, GeoSubGoal, NumericSubGoal, TimeSubGoal, SemanticSubGoal
from attrhc.evaluator import Evaluator
from attrhc.metrics import exact_match, f1_score
from attrhc.rag.pipeline import CacheMode
from attrhc.rag.prompts import GEN_SYSTEM, GEN_USER_TMPL
from attrhc.retrieval import DenseRetriever
from attrhc.utils import ensure_dir, set_seed

from data_pipeline.common import QAExample
from experiments.common import build_pipeline, seed_db_from_examples
from experiments.gptcache_wrapper import GPTCacheWrapper
from baselines.vcache import VCacheWrapper
from baselines.gencache import GenCacheWrapper
from baselines.category_cache import CategoryCacheWrapper
from baselines.context_cache import ContextCacheWrapper
from baselines.cortex import CortexWrapper
from baselines.krites import KritesWrapper, KritesLookupResult

log = logging.getLogger("exp_msmarco_balanced")


# ── Data loading ──────────────────────────────────────────────────────────────

def load_balanced_dataset(
    balanced_dir: str,
) -> tuple[list[QAExample], list[QAExample]]:
    """Return (warmup_examples, test_examples).

    test_examples carry meta["type"] ∈ {"paraphrase", "hard_negative", "novel"}
    and meta["original_qid"].
    """
    d = Path(balanced_dir)

    warmup: list[QAExample] = []
    with (d / "warmup.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            warmup.append(QAExample(
                qid=r["qid"],
                question=r["question"],
                answers=r["answers"],
                contexts=r.get("contexts", []),
                meta={},
            ))

    test: list[QAExample] = []
    with (d / "test.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            test.append(QAExample(
                qid=r["qid"],
                question=r["question"],
                answers=r["answers"],
                contexts=r.get("contexts", []),
                meta={
                    "type": r.get("type", "unknown"),
                    "original_qid": r.get("original_qid", ""),
                    "template": r.get("template", ""),
                },
            ))

    log.info(
        "Balanced dataset: %d warmup, %d test (%s)",
        len(warmup), len(test),
        ", ".join(
            f"{t}={sum(1 for e in test if e.meta['type'] == t)}"
            for t in ["paraphrase", "hard_negative", "novel"]
        ),
    )
    return warmup, test


# ── Checkpoint helpers (copied from exp_msmarco_repeat) ───────────────────────

def _load_checkpoint(out_file: Path) -> list[dict]:
    if not out_file.exists():
        return []
    rows: list[dict] = []
    with open(out_file) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def _append_checkpoint(out_file: Path, rows: list[dict]) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "a") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _run_with_checkpoint(evaluate_fn, runner, examples, config_name, out_dir):
    out_file = out_dir / f"{config_name}_per_query.jsonl"
    existing = _load_checkpoint(out_file)
    n_done = len(existing)
    if n_done > 0:
        log.info("[%s] Resuming from checkpoint: %d/%d done", config_name, n_done, len(examples))
    remaining = examples[n_done:]
    if remaining:
        new_rows, _ = evaluate_fn(runner, remaining, config_name)
        _append_checkpoint(out_file, new_rows)
    all_rows = existing + _load_checkpoint(out_file)[n_done:]
    return all_rows, _aggregate(all_rows)


# ── Metrics ───────────────────────────────────────────────────────────────────

def _percentile(vals: list[float], p: int) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = max(0, int(len(s) * p / 100) - 1)
    return round(s[idx], 1)


def _aggregate_stratum(rows: list[dict]) -> dict:
    valid = [r for r in rows if "error" not in r]
    nv = max(len(valid), 1)
    hits = [r for r in valid if r.get("hit", False)]
    fps = [r for r in hits if r.get("f1", 0.0) < 0.5]
    lats = [r["latency_ms"] for r in valid if "latency_ms" in r]
    return {
        "n": len(valid),
        "hit_rate": round(len(hits) / nv, 4),
        "fp_rate": round(len(fps) / max(len(hits), 1), 4) if hits else 0.0,
        "f1": round(sum(r.get("f1", 0) for r in valid) / nv, 4),
        "em": round(sum(r.get("em", 0) for r in valid) / nv, 4),
        "latency_p50_ms": _percentile(lats, 50),
    }


def _aggregate(rows: list[dict]) -> dict:
    valid = [r for r in rows if "error" not in r]
    nv = max(len(valid), 1)
    hits = [r for r in valid if r.get("hit", False)]
    fps = [r for r in hits if r.get("f1", 0.0) < 0.5]
    lats = [r["latency_ms"] for r in valid if "latency_ms" in r]
    n_aej_rejected = sum(r.get("n_aej_rejected", 0) for r in hits)
    hit_f1s = [r.get("f1", 0.0) for r in hits]

    # Per-stratum breakdown
    strata = ["paraphrase", "hard_negative", "novel"]
    by_type: dict[str, dict] = {}
    for t in strata:
        subset = [r for r in valid if r.get("type") == t]
        by_type[t] = _aggregate_stratum(subset)

    return {
        "n": len(rows),
        "n_valid": len(valid),
        "em": round(sum(r.get("em", 0) for r in valid) / nv, 4),
        "f1": round(sum(r.get("f1", 0) for r in valid) / nv, 4),
        "cache_hit_rate": round(len(hits) / nv, 4),
        "false_positive_rate": round(len(fps) / max(len(hits), 1), 4) if hits else 0.0,
        "n_aej_rejected": n_aej_rejected,
        "aej_intercept_rate": round(n_aej_rejected / max(len(hits), 1), 4) if hits else 0.0,
        "cache_answer_f1": round(sum(hit_f1s) / max(len(hit_f1s), 1), 4) if hit_f1s else 0.0,
        "latency_p50_ms": _percentile(lats, 50),
        "latency_p95_ms": _percentile(lats, 95),
        "llm_calls": sum(1 for r in valid if r.get("llm_called", True)),
        "total_prompt_tokens": sum(r.get("prompt_tokens", 0) for r in valid),
        "total_completion_tokens": sum(r.get("completion_tokens", 0) for r in valid),
        "total_pre_gen_prompt_tokens": sum(r.get("pre_gen_prompt_tokens", 0) for r in valid),
        "total_pre_gen_completion_tokens": sum(r.get("pre_gen_completion_tokens", 0) for r in valid),
        "by_type": by_type,
    }


# ── GPTCache runner ───────────────────────────────────────────────────────────

class GPTCacheRunner:
    def __init__(self, retriever, llm, cache: GPTCacheWrapper | None, top_k: int = 8):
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
                return {"answer": answer, "hit": True, "hit_score": round(score, 4),
                        "latency_ms": (time.time() - t0) * 1000.0,
                        "llm_called": False, "retrieve_ms": 0.0, "generate_ms": 0.0,
                        "prompt_tokens": 0, "completion_tokens": 0,
                        "pre_gen_prompt_tokens": 0, "pre_gen_completion_tokens": 0}

        t_ret = time.time()
        docs = self.retriever.retrieve(query, top_k=self.top_k)
        retrieve_ms = (time.time() - t_ret) * 1000.0
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(docs))
        t_gen = time.time()
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        generate_ms = (time.time() - t_gen) * 1000.0
        usage = resp.usage or {}
        answer = resp.text.strip()
        if self.cache is not None and answer:
            self.cache.insert(query, answer)
        return {"answer": answer, "hit": False, "hit_score": 0.0,
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": True,
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": round(generate_ms, 1),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": 0,
                "pre_gen_completion_tokens": 0}


def evaluate_gptcache(
    runner: GPTCacheRunner,
    examples: list[QAExample],
    config_name: str,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = runner.run(ex.question)
            rows.append({
                "qid": ex.qid,
                "original_qid": ex.meta.get("original_qid", ex.qid),
                "type": ex.meta.get("type", "unknown"),
                "query": ex.question,
                "gold": gold,
                "answer": res["answer"],
                "hit": res["hit"],
                "hit_score": res["hit_score"],
                "em": exact_match(res["answer"], [gold]),
                "f1": f1_score(res["answer"], [gold]),
                "latency_ms": round(res["latency_ms"], 1),
                "llm_called": res["llm_called"],
                "retrieve_ms": res["retrieve_ms"],
                "generate_ms": res["generate_ms"],
                "prompt_tokens": res.get("prompt_tokens", 0),
                "completion_tokens": res.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": res.get("pre_gen_prompt_tokens", 0),
                "pre_gen_completion_tokens": res.get("pre_gen_completion_tokens", 0),
            })
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    return rows, _aggregate(rows)


# ── GenCache runner ───────────────────────────────────────────────────────────

class GenCacheRunner:
    """GenCache generated-program cache runner.

    GenCache clusters prompt/response exemplars by the dual thresholds, then
    uses CodeGenLLM and ValidLLM to create a validated reusable program. Hits
    are program executions; stored exemplar answers are never returned.
    """

    def __init__(self, retriever, llm, cache: GenCacheWrapper | None, top_k: int = 8):
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.top_k = top_k

    def run(self, query: str) -> dict:
        t0 = time.time()
        usage_before = self.cache.generation_usage if self.cache is not None else {}
        if self.cache is not None:
            cached = self.cache.lookup(query)
            if cached is not None:
                answer, score = cached
                return {"answer": answer, "hit": True, "hit_score": round(score, 4),
                        "latency_ms": (time.time() - t0) * 1000.0,
                        "llm_called": False, "retrieve_ms": 0.0, "generate_ms": 0.0,
                        "prompt_tokens": 0, "completion_tokens": 0,
                        "pre_gen_prompt_tokens": 0, "pre_gen_completion_tokens": 0}

        t_ret = time.time()
        docs = self.retriever.retrieve(query, top_k=self.top_k)
        retrieve_ms = (time.time() - t_ret) * 1000.0
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(docs))
        t_gen = time.time()
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        generate_ms = (time.time() - t_gen) * 1000.0
        usage = resp.usage or {}
        answer = resp.text.strip()
        cache_generate_ms = 0.0
        if self.cache is not None and answer:
            t_cache_gen = time.time()
            self.cache.insert(query, answer)
            cache_generate_ms = (time.time() - t_cache_gen) * 1000.0
        usage_after = self.cache.generation_usage if self.cache is not None else {}
        return {"answer": answer, "hit": False, "hit_score": 0.0,
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": True,
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": round(generate_ms, 1),
                "cache_generate_ms": round(cache_generate_ms, 1),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": max(
                    0, usage_after.get("prompt_tokens", 0) - usage_before.get("prompt_tokens", 0)
                ),
                "pre_gen_completion_tokens": max(
                    0,
                    usage_after.get("completion_tokens", 0)
                    - usage_before.get("completion_tokens", 0),
                )}


def evaluate_gencache(
    runner: GenCacheRunner,
    examples: list[QAExample],
    config_name: str,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = runner.run(ex.question)
            rows.append({
                "qid": ex.qid,
                "original_qid": ex.meta.get("original_qid", ex.qid),
                "type": ex.meta.get("type", "unknown"),
                "query": ex.question,
                "gold": gold,
                "answer": res["answer"],
                "hit": res["hit"],
                "hit_score": res["hit_score"],
                "em": exact_match(res["answer"], [gold]),
                "f1": f1_score(res["answer"], [gold]),
                "latency_ms": round(res["latency_ms"], 1),
                "llm_called": res["llm_called"],
                "retrieve_ms": res["retrieve_ms"],
                "generate_ms": res["generate_ms"],
                "cache_generate_ms": res.get("cache_generate_ms", 0.0),
                "prompt_tokens": res.get("prompt_tokens", 0),
                "completion_tokens": res.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": res.get("pre_gen_prompt_tokens", 0),
                "pre_gen_completion_tokens": res.get("pre_gen_completion_tokens", 0),
            })
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    return rows, _aggregate(rows)


# ── vCache runner ─────────────────────────────────────────────────────────────

class VCacheStaticRunner:
    """vCache static-threshold runner — static policy, no online learning.

    Cache lookup happens first. On hit: return cached answer (fast path).
    On miss: call RAG+LLM, then force-insert the generated answer so the
    static-policy baseline participates in the same write-back protocol as
    the other caches.
    """

    def __init__(self, retriever, llm, cache: VCacheWrapper, top_k: int = 8):
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.top_k = top_k

    def run(self, query: str) -> dict:
        t0 = time.time()

        # lookup_clean(): read-only HNSW query. On miss we write back only after
        # the real RAG+LLM answer has been generated.
        cached = self.cache.lookup_clean(query)
        if cached is not None:
            answer, score = cached
            return {"answer": answer, "hit": True, "hit_score": round(score, 4),
                    "latency_ms": (time.time() - t0) * 1000.0,
                    "llm_called": False, "retrieve_ms": 0.0, "generate_ms": 0.0,
                    "prompt_tokens": 0, "completion_tokens": 0,
                    "pre_gen_prompt_tokens": 0, "pre_gen_completion_tokens": 0}

        # Miss: run RAG + LLM
        t_ret = time.time()
        docs = self.retriever.retrieve(query, top_k=self.top_k)
        retrieve_ms = (time.time() - t_ret) * 1000.0
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(docs))
        t_gen = time.time()
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        generate_ms = (time.time() - t_gen) * 1000.0
        usage = resp.usage or {}
        answer = resp.text.strip()
        if answer:
            self.cache.force_insert(query, answer)
        return {"answer": answer, "hit": False, "hit_score": 0.0,
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": True,
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": round(generate_ms, 1),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": 0,
                "pre_gen_completion_tokens": 0}


class VCacheVerifiedRunner:
    """vCache verified runner — VerifiedDecisionPolicy with online sigmoid learning.

    Uses vCache's learned per-entry decision boundary for hit/miss. On miss,
    runs RAG+LLM, applies the verified observation update, and writes back
    the generated answer only when vCache's own update rule calls for it.
    """

    def __init__(self, retriever, llm, cache: VCacheWrapper, top_k: int = 8):
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.top_k = top_k

    def run(self, query: str, gold_answer: str = "") -> dict:
        t0 = time.time()

        cached = self.cache.lookup_verified_readonly(query)
        if cached is not None:
            answer, score = cached
            return {"answer": answer, "hit": True, "hit_score": round(score, 4),
                    "latency_ms": (time.time() - t0) * 1000.0,
                    "llm_called": False, "retrieve_ms": 0.0, "generate_ms": 0.0,
                    "prompt_tokens": 0, "completion_tokens": 0,
                    "pre_gen_prompt_tokens": 0, "pre_gen_completion_tokens": 0}

        # Miss: run RAG + LLM
        t_ret = time.time()
        docs = self.retriever.retrieve(query, top_k=self.top_k)
        retrieve_ms = (time.time() - t_ret) * 1000.0
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(docs))
        t_gen = time.time()
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        generate_ms = (time.time() - t_gen) * 1000.0
        usage = resp.usage or {}
        answer = resp.text.strip()
        if answer:
            self.cache.write_back_verified_feedback(query, answer)
        return {"answer": answer, "hit": False, "hit_score": 0.0,
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": True,
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": round(generate_ms, 1),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": 0,
                "pre_gen_completion_tokens": 0}


def evaluate_vcache(
    runner: VCacheStaticRunner,
    examples: list[QAExample],
    config_name: str,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = runner.run(ex.question)
            rows.append({
                "qid": ex.qid,
                "original_qid": ex.meta.get("original_qid", ex.qid),
                "type": ex.meta.get("type", "unknown"),
                "query": ex.question,
                "gold": gold,
                "answer": res["answer"],
                "hit": res["hit"],
                "hit_score": res["hit_score"],
                "em": exact_match(res["answer"], [gold]),
                "f1": f1_score(res["answer"], [gold]),
                "latency_ms": round(res["latency_ms"], 1),
                "llm_called": res["llm_called"],
                "retrieve_ms": res["retrieve_ms"],
                "generate_ms": res["generate_ms"],
                "prompt_tokens": res.get("prompt_tokens", 0),
                "completion_tokens": res.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": res.get("pre_gen_prompt_tokens", 0),
                "pre_gen_completion_tokens": res.get("pre_gen_completion_tokens", 0),
            })
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    return rows, _aggregate(rows)


def evaluate_vcache_verified(
    runner: VCacheVerifiedRunner,
    examples: list[QAExample],
    config_name: str,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = runner.run(ex.question, gold_answer=gold)
            rows.append({
                "qid": ex.qid,
                "original_qid": ex.meta.get("original_qid", ex.qid),
                "type": ex.meta.get("type", "unknown"),
                "query": ex.question,
                "gold": gold,
                "answer": res["answer"],
                "hit": res["hit"],
                "hit_score": res["hit_score"],
                "em": exact_match(res["answer"], [gold]),
                "f1": f1_score(res["answer"], [gold]),
                "latency_ms": round(res["latency_ms"], 1),
                "llm_called": res["llm_called"],
                "retrieve_ms": res["retrieve_ms"],
                "generate_ms": res["generate_ms"],
                "prompt_tokens": res.get("prompt_tokens", 0),
                "completion_tokens": res.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": res.get("pre_gen_prompt_tokens", 0),
                "pre_gen_completion_tokens": res.get("pre_gen_completion_tokens", 0),
            })
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    return rows, _aggregate(rows)


# ── AttrSC cache entry builder + warmup injection ────────────────────────────

def _build_attrhc_entry(
    query: str,
    answer: str,
    q_emb: "np.ndarray",
    decomp,
    text_enc,
    confidence: float = 0.9,
    *,
    attr_embs: "dict[str, np.ndarray] | None" = None,
) -> CacheEntry:
    """Build a CacheEntry with typed attribute buckets from a decomposition.

    attr_embs: optional pre-computed embeddings keyed by text, produced by
    _inject_warmup_attrhc's batch encode.  When provided, text_enc is not
    called per-attribute.
    """
    from attrhc.decompose.rule_based import (
        detect_query_op as _dqop,
        extract_predicate as _epred,
        has_deictic_time as _hdt,
        extract_polar_tokens as _ept,
        extract_answer_head as _eah,
    )
    entry = CacheEntry(
        query=query,
        answer=answer,
        query_embedding=q_emb,
        confidence=confidence,
        content_tokens=set(decomp.content_tokens),
        query_op=_dqop(query),
        predicate=_epred(query),
        has_deictic=_hdt(query),
        polar_tokens=_ept(query),
        answer_head=_eah(query),
    )

    def _get_emb(txt: str) -> "np.ndarray":
        if attr_embs is not None and txt in attr_embs:
            return attr_embs[txt]
        return text_enc.encode([txt])[0].astype("float32")

    for g in decomp.sub_goals:
        if isinstance(g, EntitySubGoal):
            txt = str(g.value or "")
            if txt:
                entry.add_attribute(
                    g.type,
                    AttrPayload(value=g.value, embedding=_get_emb(txt), raw_text=txt),
                )
        elif isinstance(g, TimeSubGoal):
            ts0 = _parse_iso_to_ts(g.start)
            ts1 = _parse_iso_to_ts(g.end)
            if ts0 is None:
                ts0 = ts1
            if ts0 is not None:
                entry.add_attribute(
                    AttrType.TIME,
                    AttrPayload(
                        value=(ts0, ts1 if ts1 is not None else ts0),
                        embedding=np.zeros(1, dtype=np.float32),
                        raw_text=f"{g.start}..{g.end}",
                    ),
                )
        elif isinstance(g, NumericSubGoal):
            entry.add_attribute(
                AttrType.NUMERIC,
                AttrPayload(
                    value=g.value,
                    embedding=np.zeros(1, dtype=np.float32),
                    raw_text=str(g.value),
                ),
            )
        elif isinstance(g, GeoSubGoal):
            name = g.name or ""
            if name:
                entry.add_attribute(
                    AttrType.GEO,
                    AttrPayload(value=name, embedding=_get_emb(name), raw_text=name),
                )
    return entry


def _inject_warmup_attrhc(
    cache: AttrSC,
    decomposer: RuleBasedDecomposer,
    text_enc,
    examples: list[QAExample],
) -> int:
    """Inject gold answers into AttrSC via rule-based decomposition (no LLM).

    Batch-encodes all query + attribute texts in a single text_enc.encode()
    call to avoid per-item forward-pass overhead on CPU.
    """
    valid = [(ex, ex.answers[0]) for ex in examples if ex.answers and ex.answers[0]]
    if not valid:
        return 0

    # Step 1: decompose all queries (spaCy, fast)
    decomps = []
    for ex, _ in valid:
        try:
            decomps.append(decomposer(ex.question))
        except Exception as exc:
            log.warning("attrhc warmup decompose failed for %s: %s", ex.qid, exc)
            decomps.append(None)

    # Step 2: collect all texts to encode in one batch
    texts_to_encode: list[str] = []
    for (ex, _), decomp in zip(valid, decomps):
        texts_to_encode.append(ex.question)
        if decomp is None:
            continue
        for g in decomp.sub_goals:
            if isinstance(g, EntitySubGoal):
                txt = str(g.value or "")
                if txt:
                    texts_to_encode.append(txt)
            elif isinstance(g, GeoSubGoal):
                if g.name:
                    texts_to_encode.append(g.name)

    unique_texts = list(dict.fromkeys(texts_to_encode))  # dedupe, preserve order
    log.info("warmup batch encode: %d unique texts for %d examples", len(unique_texts), len(valid))
    all_embs = text_enc.encode(unique_texts)
    emb_map: dict[str, "np.ndarray"] = {
        t: all_embs[i].astype("float32") for i, t in enumerate(unique_texts)
    }

    # Step 3: build entries and insert
    injected = 0
    for (ex, gold), decomp in zip(valid, decomps):
        if decomp is None:
            continue
        try:
            q_emb = emb_map[ex.question]
            entry = _build_attrhc_entry(
                ex.question, gold, q_emb, decomp, text_enc, attr_embs=emb_map
            )
            cache.insert(entry)
            injected += 1
        except Exception as exc:
            log.warning("attrhc warmup inject failed for %s: %s", ex.qid, exc)
    return injected


def _inject_warmup_with_calibration(
    cache: "AttrSC",
    decomposer: RuleBasedDecomposer,
    text_enc,
    warmup_set: list[dict],
    learner: PerEntryOnlineLearner,
) -> dict[str, str | None]:
    """Inject 1983 warmup entries into cache + feed per-entry calibration observations.

    Per v6 main v2 spec: each warmup entry is decomposed, encoded, built into a
    CacheEntry (priority='original' for originals, 'derived' for paraphrase/hn),
    and inserted. For each paraphrase and hn, features (cos, phi_attr, phi_pres)
    are computed against the *parent original* entry (looked up by src_qid),
    and a (features, correct) observation is fed to the learner keyed by the
    original entry's entry_id.

    After all insertions, calls learner.fit_all_after_warmup() to fit per-entry
    and population logistic models. This pre-fits the learner so test-time
    lookups use calibrated per-entry thresholds from the first query.

    Args:
        cache: AttrSC cache (cap=200) — receives all warmup insertions.
        decomposer: RuleBasedDecomposer (spaCy NER + regex).
        text_enc: BGE text encoder (BAAI/bge-base-en-v1.5).
        warmup_set: list of dicts with keys {qid, question, answer, type, src_qid,
            priority}. MUST be ordered originals-first (as produced by
            exp_v7_main._load_warmup_set).
        learner: PerEntryOnlineLearner — receives (cos, phi_attr, phi_pres,
            correct) observations keyed by parent original entry_id.

    Returns:
        qid_to_entry_id: dict mapping each original qid → its cache entry_id
            (None if the entry was evicted during warmup).
    """
    qid_to_entry_id: dict[str, str | None] = {}
    src_qid_to_entry_id: dict[str, str] = {}

    confidence_by_type = {
        "original": 0.9,
        "paraphrase": 0.85,
        "hard_neg": 0.5,
    }

    # First pass: originals. Build qid_to_entry_id + src_qid_to_entry_id.
    for e in warmup_set:
        if e.get("type") != "original":
            continue
        q, a = e.get("question", ""), e.get("answer", "")
        if not q or not a:
            continue
        try:
            decomp = decomposer(q)
            q_emb = text_enc.encode([q])[0].astype("float32")
            entry = _build_attrhc_entry(q, a, q_emb, decomp, text_enc,
                                        confidence=confidence_by_type["original"])
            entry.priority = "original"
            cache.insert(entry)
            qid_to_entry_id[e["qid"]] = entry.entry_id
            src_qid_to_entry_id[e["qid"]] = entry.entry_id
        except Exception as exc:
            log.warning("calibration inject (original) failed for %s: %s", e.get("qid"), exc)
            qid_to_entry_id[e["qid"]] = None

    # Second pass: paraphrase + hn. Inject derived entries; for each, compute
    # features against parent original and feed learner.warmup_update().
    for e in warmup_set:
        if e.get("type") not in ("paraphrase", "hard_neg"):
            continue
        q, a = e.get("question", ""), e.get("answer", "")
        if not q or not a:
            continue
        src_qid = e.get("src_qid", "")
        parent_id = src_qid_to_entry_id.get(src_qid)
        if parent_id is None:
            continue
        parent_entry = cache.entries.get(parent_id)
        if parent_entry is None:
            continue
        try:
            decomp = decomposer(q)
            q_emb = text_enc.encode([q])[0].astype("float32")
            # Compute features BEFORE inserting derived (so parent is still cached).
            cos = float(np.dot(
                q_emb / (np.linalg.norm(q_emb) + 1e-9),
                parent_entry.query_embedding / (np.linalg.norm(parent_entry.query_embedding) + 1e-9),
            ))
            phi_a = cache._compute_phi_attr_score(parent_entry, list(decomp.sub_goals))
            from attrhc.cache.three_signal import phi_pres as _pp
            _key_terms = lambda sgs: [str(g.value).lower() for g in sgs if hasattr(g, "value") and g.value]
            terms = _key_terms(list(decomp.sub_goals))
            phi_p = float(_pp(parent_entry, terms))
            correct = (e["type"] == "paraphrase")
            # CRITICAL ordering: warmup_update on parent_entry BEFORE
            # cache.insert(derived_entry) — inserting the derived may
            # evict the parent, and we must attach obs to a still-live
            # entry. With vCache-style obs storage, the entry object is
            # the obs storage location, so the helper must take the
            # entry, not a bare id.
            learner.warmup_update(parent_entry, (cos, phi_a, phi_p), correct=correct)
            derived_entry = _build_attrhc_entry(
                q, a, q_emb, decomp, text_enc,
                confidence=confidence_by_type[e["type"]],
            )
            derived_entry.priority = "derived"
            cache.insert(derived_entry)
        except Exception as exc:
            log.warning("calibration inject (%s) failed for %s: %s",
                        e.get("type"), e.get("qid"), exc)

    learner.fit_all_after_warmup(cache)
    log.info("Calibration injection done: cache.size=%d, learner stats=%s",
             len(cache.entries), learner.stats(cache))
    return qid_to_entry_id


def _inject_warmup_with_calibration_v8(
    cache,
    decomposer,
    text_enc,
    warmup_set: list[dict],
    learner: PerEntryOnlineLearnerV8,
) -> dict:
    """Inject warmup + calibration observations for v8 learner.

    Same logic as _inject_warmup_with_calibration but calls
    learner.warmup_update (PerEntryOnlineLearnerV8 API).
    """
    import numpy as np
    qid_to_entry_id = {}
    src_qid_to_entry_id = {}

    confidence_by_type = {"original": 0.9, "paraphrase": 0.85, "hard_neg": 0.5}

    # Pass 1: inject originals
    for e in warmup_set:
        if e.get("type") != "original":
            continue
        q, a = e.get("question", ""), e.get("answer", "")
        if not q or not a:
            continue
        try:
            decomp = decomposer(q)
            q_emb = text_enc.encode([q])[0].astype("float32")
            entry = _build_attrhc_entry(q, a, q_emb, decomp, text_enc,
                                        confidence=confidence_by_type["original"])
            entry.priority = "original"
            cache.insert(entry)
            qid_to_entry_id[e["qid"]] = entry.entry_id
            src_qid_to_entry_id[e["qid"]] = entry.entry_id
        except Exception as exc:
            log.warning("v8 warmup inject (original) failed for %s: %s", e.get("qid"), exc)
            qid_to_entry_id[e.get("qid", "")] = None

    # Pass 2: inject paraphrases and hard negatives, record calibration observations
    for e in warmup_set:
        if e.get("type") not in ("paraphrase", "hard_neg"):
            continue
        q, a = e.get("question", ""), e.get("answer", "")
        if not q or not a:
            continue
        src_qid = e.get("src_qid", "")
        parent_id = src_qid_to_entry_id.get(src_qid)
        if parent_id is None:
            continue
        parent_entry = cache.entries.get(parent_id)
        if parent_entry is None:
            continue
        try:
            decomp = decomposer(q)
            q_emb = text_enc.encode([q])[0].astype("float32")
            cos = float(np.dot(
                q_emb / (np.linalg.norm(q_emb) + 1e-9),
                parent_entry.query_embedding / (np.linalg.norm(parent_entry.query_embedding) + 1e-9),
            ))
            phi_a = cache._compute_phi_attr_score(parent_entry, list(decomp.sub_goals))
            from attrhc.cache.three_signal import phi_pres as _pp
            _key_terms = lambda sgs: [str(g.value).lower() for g in sgs if hasattr(g, "value") and g.value]
            phi_p = float(_pp(parent_entry, _key_terms(list(decomp.sub_goals))))
            correct = (e["type"] == "paraphrase")
            learner.warmup_update(parent_entry, (cos, phi_a, phi_p), correct=correct)
            derived = _build_attrhc_entry(q, a, q_emb, decomp, text_enc,
                                          confidence=confidence_by_type[e["type"]])
            derived.priority = "derived"
            cache.insert(derived)
        except Exception as exc:
            log.warning("v8 warmup inject (%s) failed for %s: %s",
                        e.get("type"), e.get("qid"), exc)

    learner.fit_all_after_warmup(cache)
    log.info("v8 warmup done: cache.size=%d, learner_stats=%s",
             len(cache.entries), learner.stats(cache))
    return qid_to_entry_id


# ── AttrSC runners ────────────────────────────────────────────────────────────

class AttrSCOffRunner:
    """AttrSC-off: RuleBasedDecomposer + typed AND-filter retrieval, no cache.

    Uses the same AttrRetriever and encoder pipeline as AttrSC-static/adaptive,
    so retrieval quality is identical; only the cache lookup is absent.
    """

    def __init__(self, pipeline, decomposer: RuleBasedDecomposer, top_k: int = 8) -> None:
        self.pipeline = pipeline   # AttrSCPipeline (for retriever + encoders + gen_llm)
        self.decomposer = decomposer
        self.top_k = top_k

    def run(self, query: str) -> dict:
        t0 = time.time()
        decomp = self.decomposer(query)
        query_emb = self.pipeline.text_enc.encode([query])[0].astype("float32")
        sg_emb = self.pipeline._encode_sub_goals(decomp.sub_goals)

        t_ret = time.time()
        doc_hits = self.pipeline.retriever.retrieve_for_subgoals(
            list(decomp.sub_goals), sg_emb, query_emb, top_k=self.top_k,
        )
        retrieve_ms = (time.time() - t_ret) * 1000.0
        evidence_snips = [doc.text for doc, _ in doc_hits]

        prompt = GEN_USER_TMPL.format(
            query=query,
            evidence="\n".join(f"[{i}] {s}" for i, s in enumerate(evidence_snips)) or "(none)",
        )
        t_gen = time.time()
        resp = self.pipeline.gen_llm.generate(prompt, system=GEN_SYSTEM)
        generate_ms = (time.time() - t_gen) * 1000.0
        usage = resp.usage or {}

        return {
            "answer": resp.text.strip(),
            "hit": False,
            "hit_score": 0.0,
            "latency_ms": (time.time() - t0) * 1000.0,
            "llm_called": True,
            "retrieve_ms": round(retrieve_ms, 1),
            "generate_ms": round(generate_ms, 1),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "pre_gen_prompt_tokens": 0,
            "pre_gen_completion_tokens": 0,
        }


class AttrSCStaticRunner:
    """AttrSC-static: RuleBasedDecomposer + two-tier (hard gate + static cosine threshold).

    On cache miss, falls back to **AttrRetriever.retrieve_for_subgoals** —
    typed AND-filter retrieval. This is what differentiates AttrSC from the other
    baselines (which all use plain dense cosine top-k).
    """

    def __init__(
        self,
        retriever: "AttrRetriever",
        llm,
        cache: AttrSC,
        decomposer: RuleBasedDecomposer,
        text_enc,
        time_enc=None,
        num_enc=None,
        geo_enc=None,
        cosine_threshold: float = 0.85,
        top_k: int = 8,
        # P5: AEJ grounding_threshold (no-op for static, but accepted for unified runner API)
        grounding_threshold: float = 0.50,
        # A10: write_back=True inserts LLM answer into cache on miss (forces eviction)
        write_back: bool = False,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.decomposer = decomposer
        self.text_enc = text_enc
        # Optional sub-goal encoders; if provided, sub-goals are encoded
        # with type-specific encoders and passed to retrieve_for_subgoals
        # (the same path AttrSCOffRunner uses, with the same typed AND-filter
        # retrieval). If absent, we fall back to text-only
        # encoding.
        from attrhc.encoders import TimeEncoder, NumericEncoder, GeoEncoder
        self.time_enc = time_enc or TimeEncoder()
        self.num_enc = num_enc or NumericEncoder()
        self.geo_enc = geo_enc or GeoEncoder()
        self.cosine_threshold = cosine_threshold
        self.top_k = top_k
        # A10: write_back=True inserts LLM answer on miss → forces eviction
        self.write_back = write_back

    def _encode_sub_goals(self, sub_goals):
        """Encode sub-goals with type-specific encoders for AttrRetriever.

        Mirrors `AttrSCPipeline._encode_sub_goals` so the cache-miss
        retrieval uses the same typed AND-filter scoring as the cache-side
        phi computation.
        """
        out: dict[int, np.ndarray] = {}
        entity_texts: list[tuple[int, str]] = []
        time_goals: list[tuple[int, "TimeSubGoal"]] = []
        numeric_goals: list[tuple[int, "NumericSubGoal"]] = []
        geo_goals: list[tuple[int, "GeoSubGoal"]] = []
        raw_texts: list[tuple[int, str]] = []
        for i, g in enumerate(sub_goals):
            if isinstance(g, EntitySubGoal):
                txt = str(g.value or "")
                if txt:
                    entity_texts.append((i, txt))
            elif isinstance(g, TimeSubGoal):
                time_goals.append((i, g))
            elif isinstance(g, NumericSubGoal):
                numeric_goals.append((i, g))
            elif isinstance(g, GeoSubGoal):
                geo_goals.append((i, g))
            elif isinstance(g, SemanticSubGoal):
                txt = g.description or ""
                if txt:
                    raw_texts.append((i, txt))
        if entity_texts:
            embs = self.text_enc.encode([t for _, t in entity_texts])
            for (i, _), e in zip(entity_texts, embs):
                out[i] = e.astype(np.float32)
        if geo_goals:
            names = [g.name for _, g in geo_goals if g.name]
            embs = self.text_enc.encode(names) if names else []
            j = 0
            for i, g in geo_goals:
                if g.name:
                    out[i] = embs[j].astype(np.float32)
                    j += 1
        if time_goals:
            embs = np.stack([self.time_enc.encode(g.start, g.end) for _, g in time_goals])
            for (i, _), e in zip(time_goals, embs):
                out[i] = e.astype(np.float32)
        if numeric_goals:
            embs = np.stack([self.num_enc.encode(g.value) for _, g in numeric_goals])
            for (i, _), e in zip(numeric_goals, embs):
                out[i] = e.astype(np.float32)
        if raw_texts:
            embs = self.text_enc.encode([t for _, t in raw_texts])
            for (i, _), e in zip(raw_texts, embs):
                out[i] = e.astype(np.float32)
        return out

    def run(self, query: str) -> dict:
        t0 = time.time()
        decomp = self.decomposer(query)
        query_emb = self.text_enc.encode([query])[0].astype("float32")

        lookup = self.cache.lookup_two_tier(
            list(decomp.sub_goals), query_emb,
            cosine_threshold=self.cosine_threshold,
        )

        if lookup.state == LookupState.ALL:
            return {
                "answer": lookup.answer or "",
                "hit": True,
                "hit_score": lookup.debug.get("score", 0.0),
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": False,
                "retrieve_ms": 0.0,
                "generate_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "pre_gen_prompt_tokens": 0,
                "pre_gen_completion_tokens": 0,
            }

        # MISS → AttrRetriever with typed AND-filter retrieval. This is the
        # same retrieval path as AttrSCOffRunner — the difference is that
        # AttrSCStatic first runs the cache hard gate, so on HIT we skip
        # retrieval entirely (the cache value of AttrSC). On MISS we fall
        # back to typed AND-filter RAG instead of plain dense cosine top-k
        # (which is what every other baseline uses).
        t_ret = time.time()
        decomp_for_retrieval = self.decomposer(query)
        sg_emb = self._encode_sub_goals(decomp_for_retrieval.sub_goals)
        doc_hits = self.retriever.retrieve_for_subgoals(
            list(decomp_for_retrieval.sub_goals), sg_emb, query_emb,
            top_k=self.top_k,
        )
        retrieve_ms = (time.time() - t_ret) * 1000.0
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(doc_hits))
        t_gen = time.time()
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        # Capture generate_ms BEFORE write_back so the metric reflects
        # LLM call latency only — write_back overhead (cache.insert) is
        # measured separately in latency_ms (total time).
        generate_ms = (time.time() - t_gen) * 1000.0
        answer = resp.text.strip()

        # A10: write_back inserts the LLM answer on miss → forces eviction.
        # _build_attrhc_entry is defined at module scope; we call it
        # directly so an ImportError is loud, not silently swallowed.
        if self.write_back and answer:
            try:
                entry = _build_attrhc_entry(
                    query, answer, query_emb, decomp_for_retrieval,
                    self.text_enc, confidence=0.7,
                )
                self.cache.insert(entry)
            except Exception as exc:
                log.warning("static write_back insert failed: %s", exc)

        usage = resp.usage or {}
        return {
            "answer": answer,
            "hit": False,
            "hit_score": 0.0,
            "latency_ms": (time.time() - t0) * 1000.0,
            "llm_called": True,
            "retrieve_ms": round(retrieve_ms, 1),
            "generate_ms": round(generate_ms, 1),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "pre_gen_prompt_tokens": 0,
            "pre_gen_completion_tokens": 0,
        }


class AttrSCAdaptiveRunner:
    """AttrSC-adaptive: hard gate + PerEntryOnlineLearner per-entry threshold + AEJ feedback.

    Online learning loop:
      HIT  → phi-gated pseudo-positive: if phi_attr >= PHI_POS and phi_pres >= PHI_PRES_POS
             emit (features, correct=True) immediately, no retrieval needed.
             Rationale: paraphrase queries that pass cos+phi thresholds are almost certainly
             correct HITs; this gives the learner the positive labels it needs to fit.
      MISS → two sub-paths based on phi signals:
             (a) low-phi (phi_attr < PHI_NEG or phi_pres < PHI_PRES_NEG): strong attribute/term
                 mismatch → emit (features, correct=False) immediately, skip AEJ.
             (b) otherwise: retrieve + LLM + AEJ → emit (features, correct) from AEJ.

    This ensures each entry accumulates BOTH positive (HIT) and negative (MISS) observations,
    enabling logistic refit even at threshold=0.85 where hn_hit≈0%.

    write_back=True: on MISS, insert LLM answer into cache (cold-start variant).
    """

    # phi thresholds for pseudo-label generation (no retrieval needed)
    _PHI_POS      = 0.4   # phi_attr >= this on HIT → emit pseudo-positive
    _PHI_PRES_POS = 0.3   # phi_pres >= this on HIT → emit pseudo-positive (combined with above)
    _PHI_NEG      = 0.2   # phi_attr < this on MISS → emit instant negative (skip AEJ)
    _PHI_PRES_NEG = 0.2   # phi_pres < this on MISS → emit instant negative (skip AEJ)

    def __init__(
        self,
        retriever: "AttrRetriever",
        llm,
        cache: AttrSC,
        decomposer: RuleBasedDecomposer,
        text_enc,
        time_enc=None,
        num_enc=None,
        geo_enc=None,
        fallback_threshold: float = 0.85,
        top_k: int = 8,
        write_back: bool = False,
        # A8 ablation: which learner behaviour to use
        learner_mode: str = "adaptive",  # "adaptive" | "pop-prior"
        # P6: PerEntryOnlineLearner δ (significance level for CI)
        learner_delta: float = 0.05,
        # P5: AEJ grounding_threshold
        grounding_threshold: float = 0.50,
        # A7: verifier mode (aej / llm-judge / entity-only / no-aej)
        verifier_mode: str = "aej",
        # EXP-N6: AEJ weights (entity / keyword / attr). Default None → use
        # AttributeEnhancedJudge defaults (0.45, 0.30, 0.25). Only used when
        # verifier_mode == "aej".
        aej_entity_weight: float | None = None,
        aej_keyword_weight: float | None = None,
        aej_attr_weight: float | None = None,
        # A7: separate judge LLM (for llm-judge mode). Defaults to same LLM
        # as the answer generator (backward compat). Pass a distinct model
        # for a meaningful LLM-as-judge baseline (avoid self-consistency bias).
        judge_llm: "LLMBackend | None" = None,
        # v6 main v2: pre-built learner (already fit on warmup) + qid→entry_id
        # map.  When provided, the runner reuses the calibrated thresholds from
        # the warmup phase; otherwise it builds a fresh learner from scratch.
        learner: "PerEntryOnlineLearner | None" = None,
        qid_to_entry_id: "dict[str, str | None] | None" = None,
        # Path 1 (selective LLM escalation): if provided, use this verifier
        # directly instead of building one from verifier_mode. Lets the
        # caller inject a custom verifier (e.g. SelectiveLLMVerifier) without
        # polluting the verifier_mode enum. When None (the default), the
        # existing if/elif chain below is used — backward compatible.
        custom_verifier: "object | None" = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.decomposer = decomposer
        self.text_enc = text_enc
        from attrhc.encoders import TimeEncoder, NumericEncoder, GeoEncoder
        self.time_enc = time_enc or TimeEncoder()
        self.num_enc = num_enc or NumericEncoder()
        self.geo_enc = geo_enc or GeoEncoder()
        self.fallback_threshold = fallback_threshold
        self.top_k = top_k
        self.write_back = write_back
        self.learner_mode = learner_mode
        # v6 main v2: pre-fit learner (already calibrated on warmup) takes
        # precedence; otherwise build a fresh one.  Reusing the calibrated
        # learner means the test phase starts with data-driven per-entry
        # thresholds from the first query.
        self.learner = learner if learner is not None else PerEntryOnlineLearner(
            delta=learner_delta,        # P6
            fallback_threshold=fallback_threshold,
        )
        self.qid_to_entry_id: dict[str, str | None] = qid_to_entry_id or {}
        # A7: verifier abstraction
        from attrhc.verifier import (
            AEJVerifier, EntityOnlyVerifier, LLMJudgeVerifier, NoVerifier,
        )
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
        # Backward-compat: keep self.aej pointing to the underlying AEJ impl
        # (some code paths still reference it)
        if isinstance(self.verifier, (AEJVerifier, EntityOnlyVerifier)):
            self.aej = self.verifier._impl
        else:
            self.aej = self.verifier  # for LLMJudge/NoVerifier, .judge() is on the wrapper
        # No cache.register_learner() — observations follow the entry.

    def _encode_sub_goals(self, sub_goals):
        """Encode sub-goals with type-specific encoders for AttrRetriever.

        Mirrors `AttrSCPipeline._encode_sub_goals` so the cache-miss
        retrieval uses the same typed AND-filter scoring as the cache-side
        phi computation.
        """
        out: dict[int, np.ndarray] = {}
        entity_texts: list[tuple[int, str]] = []
        time_goals: list[tuple[int, "TimeSubGoal"]] = []
        numeric_goals: list[tuple[int, "NumericSubGoal"]] = []
        geo_goals: list[tuple[int, "GeoSubGoal"]] = []
        raw_texts: list[tuple[int, str]] = []
        for i, g in enumerate(sub_goals):
            if isinstance(g, EntitySubGoal):
                txt = str(g.value or "")
                if txt:
                    entity_texts.append((i, txt))
            elif isinstance(g, TimeSubGoal):
                time_goals.append((i, g))
            elif isinstance(g, NumericSubGoal):
                numeric_goals.append((i, g))
            elif isinstance(g, GeoSubGoal):
                geo_goals.append((i, g))
            elif isinstance(g, SemanticSubGoal):
                txt = g.description or ""
                if txt:
                    raw_texts.append((i, txt))
        if entity_texts:
            embs = self.text_enc.encode([t for _, t in entity_texts])
            for (i, _), e in zip(entity_texts, embs):
                out[i] = e.astype(np.float32)
        if geo_goals:
            names = [g.name for _, g in geo_goals if g.name]
            embs = self.text_enc.encode(names) if names else []
            j = 0
            for i, g in geo_goals:
                if g.name:
                    out[i] = embs[j].astype(np.float32)
                    j += 1
        if time_goals:
            embs = np.stack([self.time_enc.encode(g.start, g.end) for _, g in time_goals])
            for (i, _), e in zip(time_goals, embs):
                out[i] = e.astype(np.float32)
        if numeric_goals:
            embs = np.stack([self.num_enc.encode(g.value) for _, g in numeric_goals])
            for (i, _), e in zip(numeric_goals, embs):
                out[i] = e.astype(np.float32)
        if raw_texts:
            embs = self.text_enc.encode([t for _, t in raw_texts])
            for (i, _), e in zip(raw_texts, embs):
                out[i] = e.astype(np.float32)
        return out

    def run(self, query: str) -> dict:
        t0 = time.time()
        decomp = self.decomposer(query)
        query_emb = self.text_enc.encode([query])[0].astype("float32")

        t2 = lookup_tier2_adaptive(
            self.cache, list(decomp.sub_goals), query_emb, self.learner,
        )

        if t2.state == LookupState.ALL:
            # HIT: phi-gated pseudo-positive feedback (no retrieval cost)
            # A8 pop-prior: skip per-entry update (only population model used)
            if (t2.entry is not None and t2.phi >= self._PHI_POS and t2.phi_pres >= self._PHI_PRES_POS
                    and self.learner_mode == "adaptive"):
                self.learner.update(t2.entry, t2.features, True)

            # B/EXP-N5: counterfactual AEJ verification on HIT.
            # Cache HIT serves the cached answer; we additionally retrieve
            # fresh evidence and run the verifier to *measure* what AEJ
            # interception rate would be. Verdict does NOT gate the served
            # answer (counterfactual only). evidence_ids is empty for both
            # gold- and llm-mode warmup (see _build_attrhc_entry), so we
            # must re-retrieve. Adds ~50-100ms to HIT latency.
            n_aej_rejected = 0
            retrieve_ms = 0.0
            aej_accepted = True
            doc_texts_h: list[str] = []
            try:
                t_ret_h = time.time()
                sg_emb_h = self._encode_sub_goals(decomp.sub_goals)
                doc_hits_h = self.retriever.retrieve_for_subgoals(
                    list(decomp.sub_goals), sg_emb_h, query_emb,
                    top_k=self.top_k,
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
                    aej_accepted = bool(correct_h)
            except Exception as exc:
                log.warning("HIT-path AEJ verification error: %s", exc)

            # Path 2 (high-cos LLM escalation) — gated on SelectiveLLMVerifier.
            # When AEJ rejects in the configured risk zone (e.g. cos >= 0.93
            # for the v7 high_cos_hn FPs), re-call the verifier: the
            # SelectiveLLMVerifier will only invoke the LLM when features
            # actually fall in its risk zone. If the LLM also rejects, the
            # cached answer is a confirmed FP — fall through to MISS so the
            # LLM-generated answer is served. Backward-compat: when
            # self.verifier is the default AEJ (or any non-Selective
            # verifier), the second call returns the same verdict and the
            # gate is a no-op, preserving counterfactual behavior.
            n_aej_escalated = 0
            escalated_to_miss = False
            llm_judge_ms = 0.0
            llm_judge_prompt_tokens = 0
            llm_judge_completion_tokens = 0
            if not aej_accepted and self._path2_verifier_active():
                try:
                    t_judge = time.time()
                    correct_final, _ = self.verifier.judge(
                        t2.entry.answer if t2.entry is not None else (t2.answer or ""),
                        doc_texts_h, list(decomp.sub_goals),
                        features=t2.features,
                    )
                    llm_judge_ms = (time.time() - t_judge) * 1000.0
                    if not correct_final:
                        escalated_to_miss = True
                        n_aej_escalated = 1
                except Exception as exc:
                    log.warning("HIT-path LLM escalation error: %s", exc)
                    # Conservative fall-through on error
                    escalated_to_miss = True
                    n_aej_escalated = 1
                # Token accounting: the LLM judge LLM is the same instance
                # the runner holds only if it was injected via custom_verifier
                # and exposes the underlying LLM as .llm. Best-effort.
                llm_obj = getattr(self.verifier, "llm", None)
                last_usage = getattr(llm_obj, "last_usage", None) if llm_obj is not None else None
                if isinstance(last_usage, dict):
                    llm_judge_prompt_tokens = int(last_usage.get("prompt_tokens", 0) or 0)
                    llm_judge_completion_tokens = int(last_usage.get("completion_tokens", 0) or 0)

            if escalated_to_miss:
                # Fall through to MISS path. _serve_miss handles retrieval,
                # answer gen, AEJ feedback loop, and write_back. We do not
                # surface the HIT-path retrieval/verifier state — the served
                # answer is the LLM-generated one, so all cost/counter
                # fields reflect the MISS path. We do, however, surface the
                # Path 2 escalation markers so we can measure how often the
                # hook fires.
                miss_result = self._serve_miss(query, query_emb, decomp, t2, t0=t0)
                miss_result["n_aej_rejected"] = n_aej_rejected
                miss_result["n_aej_escalated"] = n_aej_escalated
                miss_result["escalation_judge_ms"] = round(llm_judge_ms, 1)
                miss_result["escalation_prompt_tokens"] = llm_judge_prompt_tokens
                miss_result["escalation_completion_tokens"] = llm_judge_completion_tokens
                return miss_result

            return {
                "answer": t2.answer or "",
                "hit": True,
                "hit_score": round(t2.cos, 4),
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": False,
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "pre_gen_prompt_tokens": 0,
                "pre_gen_completion_tokens": 0,
                "n_aej_rejected": n_aej_rejected,
                "n_aej_escalated": 0,
            }

        return self._serve_miss(query, query_emb, decomp, t2, t0=t0)

    def _path2_verifier_active(self) -> bool:
        """Whether the Path 2 escalation hook should fire.

        Gated on SelectiveLLMVerifier so that the default AEJ path (and any
        other verifier that ignores the `features` kwarg in a meaningful
        way) keeps its original counterfactual behavior.
        """
        # Local import: SelectiveLLMVerifier lives in attrhc.verifier.aej.
        from attrhc.verifier.aej import SelectiveLLMVerifier
        return isinstance(self.verifier, SelectiveLLMVerifier)

    def _serve_miss(
        self,
        query: str,
        query_emb,
        decomp,
        t2: Tier2Result,
        *,
        t0: float | None = None,
    ) -> dict:
        """MISS path: re-retrieve, generate answer via LLM, run AEJ feedback.

        Extracted from the inline MISS path so Path 2 escalation can
        re-use the same code on the HIT path. Returns a result dict with
        the same shape as the inline MISS path:

            {
                "answer": str, "hit": False, "hit_score": 0.0,
                "latency_ms": float, "llm_called": True,
                "retrieve_ms": float, "generate_ms": float,
                "prompt_tokens": int, "completion_tokens": int,
                "pre_gen_prompt_tokens": 0, "pre_gen_completion_tokens": 0,
            }

        `t0` (optional) is the wall-clock start of the enclosing `run()`
        call. When provided, `latency_ms` reflects end-to-end latency
        (i.e. what the user actually waited for); when omitted, latency
        is measured from the start of `_serve_miss` itself (useful for
        callers that want to isolate MISS-path cost).
        """
        # MISS: low-phi → instant negative (skip retrieval + AEJ)
        if (t2.entry is not None and (t2.phi < self._PHI_NEG or t2.phi_pres < self._PHI_PRES_NEG)
                and self.learner_mode == "adaptive"):
            self.learner.update(t2.entry, t2.features, False)

        t_ret = time.time()
        # Cache miss → AttrRetriever with typed AND-filter retrieval.
        # Same path as AttrSCOffRunner.
        decomp_for_retrieval = self.decomposer(query)
        sg_emb = self._encode_sub_goals(decomp_for_retrieval.sub_goals)
        doc_hits = self.retriever.retrieve_for_subgoals(
            list(decomp_for_retrieval.sub_goals), sg_emb, query_emb,
            top_k=self.top_k,
        )
        retrieve_ms = (time.time() - t_ret) * 1000.0
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(doc_hits))
        t_gen = time.time()
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        answer = resp.text.strip()
        generate_ms = (time.time() - t_gen) * 1000.0

        # MISS: phi 信号模糊时用 verifier 确认正负标签
        if (t2.entry is not None and not (t2.phi < self._PHI_NEG or t2.phi_pres < self._PHI_PRES_NEG)
                and self.learner_mode == "adaptive"):
            try:
                doc_texts = [d.text for d, _ in doc_hits]
                correct, _ = self.verifier.judge(
                    str(t2.entry.answer) if not isinstance(t2.entry.answer, str)
                    else t2.entry.answer,
                    doc_texts, list(decomp.sub_goals),
                    features=t2.features,
                )
                self.learner.update(t2.entry, t2.features, correct)
            except Exception as exc:
                log.warning("AEJ feedback error: %s", exc)

        if self.write_back and answer:
            try:
                entry = _build_attrhc_entry(
                    query, answer, query_emb, decomp, self.text_enc, confidence=0.7,
                )
                self.cache.insert(entry)
            except Exception as exc:
                log.warning("write_back insert failed: %s", exc)

        usage = resp.usage or {}
        latency_t0 = t0 if t0 is not None else time.time()
        return {
            "answer": answer,
            "hit": False,
            "hit_score": 0.0,
            "latency_ms": (time.time() - latency_t0) * 1000.0,
            "llm_called": True,
            "retrieve_ms": round(retrieve_ms, 1),
            "generate_ms": round(generate_ms, 1),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "pre_gen_prompt_tokens": 0,
            "pre_gen_completion_tokens": 0,
        }


def evaluate_attrhc(
    runner,
    examples: list[QAExample],
    config_name: str,
    *,
    use_feedback: bool = False,
) -> tuple[list[dict], dict]:
    """Evaluate an AttrSC runner (static or adaptive) on a list of examples."""
    rows: list[dict] = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = runner.run(ex.question)
            em = exact_match(res["answer"], [gold])
            f1 = f1_score(res["answer"], [gold])
            rows.append({
                "qid": ex.qid,
                "original_qid": ex.meta.get("original_qid", ex.qid),
                "type": ex.meta.get("type", "unknown"),
                "query": ex.question,
                "gold": gold,
                "answer": res["answer"],
                "hit": res["hit"],
                "hit_score": res["hit_score"],
                "em": em,
                "f1": f1,
                "latency_ms": round(res["latency_ms"], 1),
                "llm_called": res["llm_called"],
                "retrieve_ms": res["retrieve_ms"],
                "generate_ms": res["generate_ms"],
                "prompt_tokens": res.get("prompt_tokens", 0),
                "completion_tokens": res.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": res.get("pre_gen_prompt_tokens", 0),
                "pre_gen_completion_tokens": res.get("pre_gen_completion_tokens", 0),
                "n_aej_rejected": res.get("n_aej_rejected", 0),
            })
            # Record feedback for adaptive runner
            if use_feedback and res.get("hit") and res.get("entry_id"):
                runner.feedback(res["entry_id"], res.get("omega", 0.0), f1)
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    return rows, _aggregate(rows)


# ── AttrSC v8 runner ──────────────────────────────────────────────────────────

class AttrSCAdaptiveV8Runner:
    """AttrSC adaptive v8: per-signal stacking EXPLORE/EXPLOIT (vCache-verified style)."""

    def __init__(
        self,
        retriever,
        gen_llm,
        *,
        cache,
        decomposer,
        text_enc,
        fallback_threshold: float = 0.85,
        top_k: int = 8,
        learner: PerEntryOnlineLearnerV8 | None = None,
    ) -> None:
        from attrhc.cache.aej import AttributeEnhancedJudge
        self.retriever = retriever
        self.gen_llm = gen_llm
        self.cache = cache
        self.decomposer = decomposer
        self.text_enc = text_enc
        self.fallback_threshold = fallback_threshold
        self.top_k = top_k
        self.learner = learner or PerEntryOnlineLearnerV8()
        self.aej = AttributeEnhancedJudge()
        self.n_exploit = 0
        self.n_explore_accept = 0
        self.n_explore_reject = 0
        self.n_miss = 0

    def lookup(self, query: str) -> dict:
        import time
        t0 = time.time()
        decomp = self.decomposer(query)
        q_emb = self.text_enc.encode([query])[0].astype("float32")
        sub_goals = list(decomp.sub_goals)

        t2 = lookup_tier2_v8(self.cache, sub_goals, q_emb, self.learner)

        if t2.entry is None:
            # No Tier-1 candidates → RAG + LLM
            self.n_miss += 1
            return self._serve_miss(query, t2, t0=t0)

        if t2.action == "EXPLOIT":
            self.n_exploit += 1
            self._background_aej(t2, sub_goals)
            return {
                "answer": t2.answer,
                "hit": True,
                "hit_score": t2.cos,
                "action": "exploit",
                "p_correct": t2.p_correct,
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": False,
            }

        # EXPLORE: run AEJ inline
        doc_texts = self._retrieve_docs(query)
        aej_correct, _ = self.aej.judge(
            t2.entry.answer, doc_texts, sub_goals,
        )
        self.learner.update(t2.entry, t2.features, aej_correct)

        if aej_correct:
            self.n_explore_accept += 1
            t2.entry.touch()
            return {
                "answer": t2.entry.answer,
                "hit": True,
                "hit_score": t2.cos,
                "action": "explore_accept",
                "p_correct": t2.p_correct,
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": False,
            }

        self.n_explore_reject += 1
        return self._serve_miss(query, t2, t0=t0, doc_texts=doc_texts)

    def _retrieve_docs(self, query: str) -> list[str]:
        try:
            results = self.retriever.retrieve(query, top_k=self.top_k)
            return [d.text for d, _ in results]
        except Exception:
            return []

    def _serve_miss(self, query, t2, *, t0, doc_texts=None):
        import time
        if doc_texts is None:
            doc_texts = self._retrieve_docs(query)
        context = "\n".join(doc_texts)
        answer = self.gen_llm.generate(
            f"Answer the question based on the context.\nContext: {context}\nQuestion: {query}\nAnswer:"
        ).text
        return {
            "answer": answer,
            "hit": False,
            "hit_score": t2.cos,
            "action": "miss",
            "p_correct": t2.p_correct,
            "latency_ms": (time.time() - t0) * 1000.0,
            "llm_called": True,
        }

    def _background_aej(self, t2: Tier2V8Result, sub_goals) -> None:
        import threading
        def _run():
            try:
                doc_texts = self._retrieve_docs(t2.entry.query if t2.entry else "")
                aej_correct, _ = self.aej.judge(
                    t2.entry.answer if t2.entry else "", doc_texts, sub_goals,
                )
                if t2.entry is not None:
                    self.learner.update(t2.entry, t2.features, aej_correct)
            except Exception as exc:
                log.debug("background AEJ error: %s", exc)
        threading.Thread(target=_run, daemon=True).start()


def evaluate_attrhc_v8(
    runner: AttrSCAdaptiveV8Runner,
    examples: list,
    config_name: str,
) -> tuple[list[dict], dict]:
    """Evaluate AttrSCAdaptiveV8Runner on a list of examples."""
    rows: list[dict] = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            result = runner.lookup(ex.question)
            em = exact_match(result["answer"], [gold])
            f1 = f1_score(result["answer"], [gold])
            rows.append({
                "qid": ex.qid,
                "original_qid": ex.meta.get("original_qid", ex.qid),
                "type": ex.meta.get("type", "unknown"),
                "query": ex.question,
                "gold": gold,
                "answer": result["answer"],
                "hit": result["hit"],
                "hit_score": result.get("hit_score", 0.0),
                "em": em,
                "f1": f1,
                "latency_ms": round(result.get("latency_ms", 0.0), 1),
                "llm_called": result.get("llm_called", False),
                "action": result.get("action", ""),
                "p_correct": result.get("p_correct", 0.0),
            })
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    return rows, _aggregate(rows)


# ── AttrSC adaptive v5 runner (τ(e,q) closed-form threshold) ─────────────────

class AttrSCAdaptiveV5Runner:
    """AttrSC adaptive v5: closed-form τ(e,q) Tier 2 threshold.

    No online learning — threshold is computed analytically from:
      τ(e, q) = τ_base + α·Ψ_exp(e,q) + β·V(e)·(1−A_exp(q))

    Ψ_exp: explicit attribute conflict (entity/year/numeric/geo mismatch)
    V(e):  domain volatility of the entry (financial=0.8, encyclopedic=0.1)
    A_exp: explicit anchoring of the query (absolute date/entity/geo present)

    This directly targets the 84/104 implicit-time-sensitive FPs in CRAG
    without requiring per-entry training data.
    """

    def __init__(
        self,
        retriever,
        llm,
        *,
        cache: AttrSC,
        decomposer: RuleBasedDecomposer,
        text_enc,
        time_enc=None,
        num_enc=None,
        geo_enc=None,
        tau_base: float = 0.85,
        alpha: float = 0.07,
        beta: float = 0.07,
        gamma: float = 0.0,
        tau_min: float = 0.75,
        tau_max: float = 0.97,
        top_k: int = 8,
        enabled_checks: "set[str] | None" = None,
        write_back: bool = False,
        write_back_threshold: float = 0.7,
        write_back_mode: str = "asr",
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.decomposer = decomposer
        self.text_enc = text_enc
        from attrhc.encoders import TimeEncoder, NumericEncoder, GeoEncoder
        self.time_enc = time_enc or TimeEncoder()
        self.num_enc = num_enc or NumericEncoder()
        self.geo_enc = geo_enc or GeoEncoder()
        self.tau_base = tau_base
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.top_k = top_k
        self.enabled_checks = enabled_checks  # None = all checks (C1.1–C1.6)
        self.write_back = write_back
        self.write_back_threshold = write_back_threshold
        self.write_back_mode = write_back_mode.replace("-", "_").lower()
        if self.write_back_mode not in {"asr", "all"}:
            raise ValueError("write_back_mode must be 'asr' or 'all'")
        self.evaluator = Evaluator(llm) if write_back and self.write_back_mode == "asr" else None

    def _encode_sub_goals(self, sub_goals):
        """Encode sub-goals with the same typed encoders used by AttrSC static."""
        out: dict[int, np.ndarray] = {}
        entity_texts: list[tuple[int, str]] = []
        time_goals: list[tuple[int, "TimeSubGoal"]] = []
        numeric_goals: list[tuple[int, "NumericSubGoal"]] = []
        geo_goals: list[tuple[int, "GeoSubGoal"]] = []
        raw_texts: list[tuple[int, str]] = []
        for i, g in enumerate(sub_goals):
            if isinstance(g, EntitySubGoal):
                txt = str(g.value or "")
                if txt:
                    entity_texts.append((i, txt))
            elif isinstance(g, TimeSubGoal):
                time_goals.append((i, g))
            elif isinstance(g, NumericSubGoal):
                numeric_goals.append((i, g))
            elif isinstance(g, GeoSubGoal):
                geo_goals.append((i, g))
            elif isinstance(g, SemanticSubGoal):
                txt = g.description or ""
                if txt:
                    raw_texts.append((i, txt))
        if entity_texts:
            embs = self.text_enc.encode([t for _, t in entity_texts])
            for (i, _), e in zip(entity_texts, embs):
                out[i] = e.astype(np.float32)
        if geo_goals:
            names = [g.name for _, g in geo_goals if g.name]
            embs = self.text_enc.encode(names) if names else []
            j = 0
            for i, g in geo_goals:
                if g.name:
                    out[i] = embs[j].astype(np.float32)
                    j += 1
        if time_goals:
            embs = np.stack([self.time_enc.encode(g.start, g.end) for _, g in time_goals])
            for (i, _), e in zip(time_goals, embs):
                out[i] = e.astype(np.float32)
        if numeric_goals:
            embs = np.stack([self.num_enc.encode(g.value) for _, g in numeric_goals])
            for (i, _), e in zip(numeric_goals, embs):
                out[i] = e.astype(np.float32)
        if raw_texts:
            embs = self.text_enc.encode([t for _, t in raw_texts])
            for (i, _), e in zip(raw_texts, embs):
                out[i] = e.astype(np.float32)
        return out

    def run(self, query: str) -> dict:
        t0 = time.time()
        decomp = self.decomposer(query)
        q_emb = self.text_enc.encode([query])[0].astype("float32")
        sub_goals = list(decomp.sub_goals)

        t2 = lookup_tier2_v5(
            self.cache, sub_goals, q_emb, query,
            tau_base=self.tau_base,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            tau_min=self.tau_min,
            tau_max=self.tau_max,
            enabled_checks=self.enabled_checks,
        )

        if t2.state == LookupState.ALL:
            return {
                "answer": t2.answer,
                "hit": True,
                "hit_score": t2.cos,
                "tau": t2.tau,
                "psi_exp": t2.psi_exp,
                "v_e": t2.v_e,
                "a_exp": t2.a_exp,
                "psi_struct": t2.psi_struct,
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": False,
                "retrieve_ms": 0.0,
                "generate_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "pre_gen_prompt_tokens": 0,
                "pre_gen_completion_tokens": 0,
            }

        # MISS → AttrRetriever with typed AND-filter retrieval, matching
        # AttrSCStaticRunner and AttrSCOffRunner.
        t_ret = time.time()
        decomp_for_retrieval = self.decomposer(query)
        sg_emb = self._encode_sub_goals(decomp_for_retrieval.sub_goals)
        doc_hits = self.retriever.retrieve_for_subgoals(
            list(decomp_for_retrieval.sub_goals), sg_emb, q_emb,
            top_k=self.top_k,
        )
        retrieve_ms = (time.time() - t_ret) * 1000.0
        doc_texts = [d.text for d, _ in doc_hits]
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(doc_hits))
        t_gen = time.time()
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        generate_ms = (time.time() - t_gen) * 1000.0
        usage = resp.usage or {}
        answer = resp.text.strip()
        eval_usage = {}
        if self.write_back and answer:
            try:
                if self.write_back_mode == "all":
                    quality = 1.0
                else:
                    report = self.evaluator.evaluate(query, decomp_for_retrieval, answer, doc_texts)
                    eval_usage = self.evaluator._last_usage or {}
                    quality = float(report.asr.overall)
                if self.write_back_mode == "all" or quality >= self.write_back_threshold:
                    entry = _build_attrhc_entry(
                        query, answer, q_emb, decomp_for_retrieval,
                        self.text_enc, confidence=quality,
                    )
                    self.cache.insert(entry)
            except Exception as exc:
                log.warning("adaptive_v5 write_back insert failed: %s", exc)
        return {
            "answer": answer,
            "hit": False,
            "hit_score": t2.cos,
            "tau": t2.tau,
            "psi_exp": t2.psi_exp,
            "v_e": t2.v_e,
            "a_exp": t2.a_exp,
            "psi_struct": t2.psi_struct,
            "latency_ms": (time.time() - t0) * 1000.0,
            "llm_called": True,
            "retrieve_ms": round(retrieve_ms, 1),
            "generate_ms": round(generate_ms, 1),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "pre_gen_prompt_tokens": eval_usage.get("prompt_tokens", 0),
            "pre_gen_completion_tokens": eval_usage.get("completion_tokens", 0),
        }


def evaluate_attrhc_v5(
    runner: AttrSCAdaptiveV5Runner,
    examples: list,
    config_name: str,
) -> tuple[list[dict], dict]:
    """Evaluate AttrSCAdaptiveV5Runner."""
    rows: list[dict] = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            result = runner.run(ex.question)
            em = exact_match(result["answer"], [gold])
            f1 = f1_score(result["answer"], [gold])
            rows.append({
                "qid": ex.qid,
                "original_qid": ex.meta.get("original_qid", ex.qid),
                "type": ex.meta.get("type", "unknown"),
                "query": ex.question,
                "gold": gold,
                "answer": result["answer"],
                "hit": result["hit"],
                "hit_score": result.get("hit_score", 0.0),
                "em": em,
                "f1": f1,
                "latency_ms": round(result.get("latency_ms", 0.0), 1),
                "llm_called": result.get("llm_called", False),
                "retrieve_ms": result.get("retrieve_ms", 0.0),
                "generate_ms": result.get("generate_ms", 0.0),
                "prompt_tokens": result.get("prompt_tokens", 0),
                "completion_tokens": result.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": result.get("pre_gen_prompt_tokens", 0),
                "pre_gen_completion_tokens": result.get("pre_gen_completion_tokens", 0),
                "tau": round(result.get("tau", 0.0), 4),
                "psi_exp": round(result.get("psi_exp", 0.0), 4),
                "v_e": round(result.get("v_e", 0.0), 4),
                "a_exp": round(result.get("a_exp", 0.0), 4),
                "psi_struct": round(result.get("psi_struct", 0.0), 4),
            })
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    return rows, _aggregate(rows)


# ── CategoryCache runner ──────────────────────────────────────────────────────

class CategoryCacheRunner:
    """Category-aware semantic cache: per-domain cosine lookup (arXiv:2510.26835).

    On miss, generated answers are written back into the matching category.
    """

    def __init__(self, retriever, llm, cache: CategoryCacheWrapper, top_k: int = 8):
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.top_k = top_k

    def run(self, query: str, domain: str = "default") -> dict:
        t0 = time.time()
        cached = self.cache.lookup(query, category=domain)
        if cached is not None:
            answer, score = cached
            return {"answer": answer, "hit": True, "hit_score": round(score, 4),
                    "latency_ms": (time.time() - t0) * 1000.0,
                    "llm_called": False, "retrieve_ms": 0.0, "generate_ms": 0.0,
                    "prompt_tokens": 0, "completion_tokens": 0,
                    "pre_gen_prompt_tokens": 0, "pre_gen_completion_tokens": 0}

        t_ret = time.time()
        docs = self.retriever.retrieve(query, top_k=self.top_k)
        retrieve_ms = (time.time() - t_ret) * 1000.0
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(docs))
        t_gen = time.time()
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        generate_ms = (time.time() - t_gen) * 1000.0
        usage = resp.usage or {}
        answer = resp.text.strip()
        if answer:
            self.cache.insert(query, answer, category=domain)
        return {"answer": answer, "hit": False, "hit_score": 0.0,
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": True,
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": round(generate_ms, 1),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": 0,
                "pre_gen_completion_tokens": 0}


def evaluate_category_cache(
    runner: CategoryCacheRunner,
    examples: list[QAExample],
    config_name: str,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        domain = ex.meta.get("domain", "default")
        try:
            res = runner.run(ex.question, domain=domain)
            rows.append({
                "qid": ex.qid,
                "original_qid": ex.meta.get("original_qid", ex.qid),
                "type": ex.meta.get("type", "unknown"),
                "query": ex.question,
                "gold": gold,
                "answer": res["answer"],
                "hit": res["hit"],
                "hit_score": res["hit_score"],
                "em": exact_match(res["answer"], [gold]),
                "f1": f1_score(res["answer"], [gold]),
                "latency_ms": round(res["latency_ms"], 1),
                "llm_called": res["llm_called"],
                "retrieve_ms": res["retrieve_ms"],
                "generate_ms": res["generate_ms"],
                "prompt_tokens": res.get("prompt_tokens", 0),
                "completion_tokens": res.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": res.get("pre_gen_prompt_tokens", 0),
                "pre_gen_completion_tokens": res.get("pre_gen_completion_tokens", 0),
            })
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    return rows, _aggregate(rows)


# ── ContextCache runner ───────────────────────────────────────────────────────

class ContextCacheRunner:
    """Single-turn ContextCache runner (degenerate flat cosine, no history).

    On miss, generated answers are written back into the cache.
    """

    def __init__(self, retriever, llm, cache: ContextCacheWrapper, top_k: int = 8):
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.top_k = top_k

    def run(self, query: str) -> dict:
        t0 = time.time()
        cached = self.cache.lookup(query)
        if cached is not None:
            answer, score = cached
            return {"answer": answer, "hit": True, "hit_score": round(score, 4),
                    "latency_ms": (time.time() - t0) * 1000.0,
                    "llm_called": False, "retrieve_ms": 0.0, "generate_ms": 0.0,
                    "prompt_tokens": 0, "completion_tokens": 0,
                    "pre_gen_prompt_tokens": 0, "pre_gen_completion_tokens": 0}

        t_ret = time.time()
        docs = self.retriever.retrieve(query, top_k=self.top_k)
        retrieve_ms = (time.time() - t_ret) * 1000.0
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(docs))
        t_gen = time.time()
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        generate_ms = (time.time() - t_gen) * 1000.0
        usage = resp.usage or {}
        answer = resp.text.strip()
        if answer:
            self.cache.insert(query, answer)
        return {"answer": answer, "hit": False, "hit_score": 0.0,
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": True,
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": round(generate_ms, 1),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": 0,
                "pre_gen_completion_tokens": 0}


def evaluate_context_cache(
    runner: ContextCacheRunner,
    examples: list[QAExample],
    config_name: str,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = runner.run(ex.question)
            rows.append({
                "qid": ex.qid,
                "original_qid": ex.meta.get("original_qid", ex.qid),
                "type": ex.meta.get("type", "unknown"),
                "query": ex.question,
                "gold": gold,
                "answer": res["answer"],
                "hit": res["hit"],
                "hit_score": res["hit_score"],
                "em": exact_match(res["answer"], [gold]),
                "f1": f1_score(res["answer"], [gold]),
                "latency_ms": round(res["latency_ms"], 1),
                "llm_called": res["llm_called"],
                "retrieve_ms": res["retrieve_ms"],
                "generate_ms": res["generate_ms"],
                "prompt_tokens": res.get("prompt_tokens", 0),
                "completion_tokens": res.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": res.get("pre_gen_prompt_tokens", 0),
                "pre_gen_completion_tokens": res.get("pre_gen_completion_tokens", 0),
            })
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    return rows, _aggregate(rows)


# ── Cortex runner ─────────────────────────────────────────────────────────────

class CortexRunner:
    """Two-stage Cortex runner: cosine filter + LLM semantic judge (arXiv:2509.17360).

    Judge tokens are reported as pre_gen_* even when the judge rejects (tokens spent).
    On Stage-1 miss the judge is not called; pre_gen_* = 0.
    """

    def __init__(self, retriever, llm, cache: CortexWrapper, top_k: int = 8):
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.top_k = top_k

    def run(self, query: str) -> dict:
        t0 = time.time()
        result = self.cache.lookup(query)

        stage1_sim = 0.0  # preserved for judge-reject rows
        if result is not None:
            answer, score, judge_usage = result
            stage1_sim = score
            pre_pt = judge_usage.get("prompt_tokens", 0)
            pre_ct = judge_usage.get("completion_tokens", 0)
            if answer:
                # Stage-2 judge approved (non-empty sentinel)
                return {"answer": answer, "hit": True, "hit_score": round(score, 4),
                        "latency_ms": (time.time() - t0) * 1000.0,
                        "llm_called": False, "retrieve_ms": 0.0, "generate_ms": 0.0,
                        "prompt_tokens": 0, "completion_tokens": 0,
                        "pre_gen_prompt_tokens": pre_pt,
                        "pre_gen_completion_tokens": pre_ct}
            # Stage-2 judge rejected (empty-string sentinel) — tokens spent, must generate
            judge_usage_captured = {"pre_gen_prompt_tokens": pre_pt,
                                    "pre_gen_completion_tokens": pre_ct}
        else:
            # Stage-1 miss — no judge called
            judge_usage_captured = {"pre_gen_prompt_tokens": 0,
                                    "pre_gen_completion_tokens": 0}

        t_ret = time.time()
        docs = self.retriever.retrieve(query, top_k=self.top_k)
        retrieve_ms = (time.time() - t_ret) * 1000.0
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(docs))
        t_gen = time.time()
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        generate_ms = (time.time() - t_gen) * 1000.0
        usage = resp.usage or {}
        answer = resp.text.strip()
        if answer:
            self.cache.insert(query, answer)
        return {"answer": answer, "hit": False,
                "hit_score": round(stage1_sim, 4),  # Stage-1 sim preserved; 0.0 on pure miss
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": True,
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": round(generate_ms, 1),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                **judge_usage_captured}


def evaluate_cortex(
    runner: CortexRunner,
    examples: list[QAExample],
    config_name: str,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = runner.run(ex.question)
            rows.append({
                "qid": ex.qid,
                "original_qid": ex.meta.get("original_qid", ex.qid),
                "type": ex.meta.get("type", "unknown"),
                "query": ex.question,
                "gold": gold,
                "answer": res["answer"],
                "hit": res["hit"],
                "hit_score": res["hit_score"],
                "em": exact_match(res["answer"], [gold]),
                "f1": f1_score(res["answer"], [gold]),
                "latency_ms": round(res["latency_ms"], 1),
                "llm_called": res["llm_called"],
                "retrieve_ms": res["retrieve_ms"],
                "generate_ms": res["generate_ms"],
                "prompt_tokens": res.get("prompt_tokens", 0),
                "completion_tokens": res.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": res.get("pre_gen_prompt_tokens", 0),
                "pre_gen_completion_tokens": res.get("pre_gen_completion_tokens", 0),
            })
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    return rows, _aggregate(rows)


# ── Krites runner ─────────────────────────────────────────────────────────────

class KritesRunner:
    """Two-tier Krites runner: static (warmup) + dynamic (test-time) tiers
    with synchronous LLM VerifyAndPromote in the grey zone (arXiv:2602.13165).

    Grey-zone verification runs immediately after generation (synchronous).
    Judge tokens are reported as pre_gen_* tokens.
    """

    def __init__(
        self,
        retriever,
        llm,
        cache: KritesWrapper,
        judge_llm=None,
        top_k: int = 8,
    ):
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.judge_llm = judge_llm
        self.top_k = top_k

    def run(self, query: str) -> dict:
        t0 = time.time()
        lookup = self.cache.lookup(query)

        if lookup.hit:
            return {"answer": lookup.answer, "hit": True,
                    "hit_score": round(lookup.sim, 4),
                    "latency_ms": (time.time() - t0) * 1000.0,
                    "llm_called": False, "retrieve_ms": 0.0, "generate_ms": 0.0,
                    "prompt_tokens": 0, "completion_tokens": 0,
                    "pre_gen_prompt_tokens": 0, "pre_gen_completion_tokens": 0}

        # MISS: RAG + LLM
        t_ret = time.time()
        docs = self.retriever.retrieve(query, top_k=self.top_k)
        retrieve_ms = (time.time() - t_ret) * 1000.0
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(docs))
        t_gen = time.time()
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        answer = resp.text.strip()
        generate_ms = (time.time() - t_gen) * 1000.0
        usage = resp.usage or {}

        # Always insert generated answer into dynamic cache
        self.cache.insert_dynamic(query, answer)

        # Grey zone: verify if static candidate is semantically equivalent
        pre_pt = pre_ct = 0
        if lookup.grey_zone and lookup.static_candidate is not None and self.judge_llm is not None:
            cached_q, cached_a = lookup.static_candidate
            judge_usage = self.cache.verify_and_promote(query, cached_q, cached_a, self.judge_llm)
            pre_pt = judge_usage.get("prompt_tokens", 0)
            pre_ct = judge_usage.get("completion_tokens", 0)

        return {"answer": answer, "hit": False, "hit_score": round(max(0.0, lookup.sim), 4),
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": True,
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": round(generate_ms, 1),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": pre_pt,
                "pre_gen_completion_tokens": pre_ct}


def evaluate_krites(
    runner: KritesRunner,
    examples: list[QAExample],
    config_name: str,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = runner.run(ex.question)
            rows.append({
                "qid": ex.qid,
                "original_qid": ex.meta.get("original_qid", ex.qid),
                "type": ex.meta.get("type", "unknown"),
                "query": ex.question,
                "gold": gold,
                "answer": res["answer"],
                "hit": res["hit"],
                "hit_score": res["hit_score"],
                "em": exact_match(res["answer"], [gold]),
                "f1": f1_score(res["answer"], [gold]),
                "latency_ms": round(res["latency_ms"], 1),
                "llm_called": res["llm_called"],
                "retrieve_ms": res["retrieve_ms"],
                "generate_ms": res["generate_ms"],
                "prompt_tokens": res.get("prompt_tokens", 0),
                "completion_tokens": res.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": res.get("pre_gen_prompt_tokens", 0),
                "pre_gen_completion_tokens": res.get("pre_gen_completion_tokens", 0),
            })
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    return rows, _aggregate(rows)


# ── EXP-N2 obvious baselines (self_query / hybrid / metadata_postfilter) ────


class MetadataPostfilterRunner:
    """EXP-N2 baseline: dense top-K → exact metadata filter on typed attrs."""

    def __init__(self, retriever, llm, top_k: int = 8):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        from attrhc.decompose.rule_based import RuleBasedDecomposer
        self.decomposer = RuleBasedDecomposer()

    def run(self, query: str) -> dict:
        t0 = time.time()
        decomp = self.decomposer(query)
        t_ret = time.time()
        hits = self.retriever.retrieve(query, list(decomp.sub_goals), top_k=self.top_k)
        retrieve_ms = (time.time() - t_ret) * 1000.0
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(hits))
        t_gen = time.time()
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        generate_ms = (time.time() - t_gen) * 1000.0
        usage = resp.usage or {}
        return {"answer": resp.text.strip(), "hit": False, "hit_score": 0.0,
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": True,
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": round(generate_ms, 1),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": 0, "pre_gen_completion_tokens": 0,
                # Diagnostic: did the postfilter actually filter, or fall back?
                "metadata_postfilter_fallback": getattr(
                    self.retriever, "n_fallbacks", 0
                ),}


class HybridSearchRunner:
    """EXP-N2 baseline: BM25 + BGE dense + RRF (k=60) fusion."""

    def __init__(self, retriever, llm, top_k: int = 8):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        from attrhc.decompose.rule_based import RuleBasedDecomposer
        self.decomposer = RuleBasedDecomposer()

    def run(self, query: str) -> dict:
        t0 = time.time()
        t_ret = time.time()
        hits = self.retriever.retrieve(query, top_k=self.top_k)
        retrieve_ms = (time.time() - t_ret) * 1000.0
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(hits))
        t_gen = time.time()
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        generate_ms = (time.time() - t_gen) * 1000.0
        usage = resp.usage or {}
        return {"answer": resp.text.strip(), "hit": False, "hit_score": 0.0,
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": True,
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": round(generate_ms, 1),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": 0, "pre_gen_completion_tokens": 0}


class SelfQueryRunner:
    """EXP-N2 baseline: LLM-extract-subgoals + dense top-K + filter (LangChain pattern)."""

    def __init__(self, retriever, llm, top_k: int = 8):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        from attrhc.decompose.rule_based import RuleBasedDecomposer
        self.decomposer = RuleBasedDecomposer()

    def run(self, query: str) -> dict:
        t0 = time.time()
        decomp = self.decomposer(query)
        t_ret = time.time()
        hits = self.retriever.retrieve(query, list(decomp.sub_goals), top_k=self.top_k)
        retrieve_ms = (time.time() - t_ret) * 1000.0
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(hits))
        t_gen = time.time()
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        generate_ms = (time.time() - t_gen) * 1000.0
        usage = resp.usage or {}
        return {"answer": resp.text.strip(), "hit": False, "hit_score": 0.0,
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": True,
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": round(generate_ms, 1),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": 0, "pre_gen_completion_tokens": 0}


def evaluate_metadata_postfilter(
    runner: MetadataPostfilterRunner,
    examples: list[QAExample],
    config_name: str,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    n_fallback_total = 0
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = runner.run(ex.question)
            n_fallback_total += res.get("metadata_postfilter_fallback", 0)
            rows.append({
                "qid": ex.qid,
                "original_qid": ex.meta.get("original_qid", ex.qid),
                "type": ex.meta.get("type", "unknown"),
                "query": ex.question,
                "gold": gold,
                "answer": res["answer"],
                "hit": res["hit"],
                "hit_score": res["hit_score"],
                "em": exact_match(res["answer"], [gold]),
                "f1": f1_score(res["answer"], [gold]),
                "latency_ms": round(res["latency_ms"], 1),
                "llm_called": res["llm_called"],
                "retrieve_ms": res["retrieve_ms"],
                "generate_ms": res["generate_ms"],
                "prompt_tokens": res.get("prompt_tokens", 0),
                "completion_tokens": res.get("completion_tokens", 0),
                "pre_gen_prompt_tokens": res.get("pre_gen_prompt_tokens", 0),
                "pre_gen_completion_tokens": res.get("pre_gen_completion_tokens", 0),
            })
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    # Surface the metadata_postfilter fallback rate so the report can
    # tell whether the filter actually filtered or degenerated to dense top-k.
    log.info("[%s] metadata_postfilter fallback rate: %d/%d (%.1f%%) queries fell back to unfiltered",
             config_name, n_fallback_total, len(examples),
             100.0 * n_fallback_total / max(len(examples), 1))
    agg = _aggregate(rows)
    agg["metadata_postfilter_fallbacks"] = n_fallback_total
    agg["metadata_postfilter_fallback_rate"] = n_fallback_total / max(len(examples), 1)
    return rows, agg


def evaluate_hybrid_search(
    runner: HybridSearchRunner,
    examples: list[QAExample],
    config_name: str,
) -> tuple[list[dict], dict]:
    return evaluate_metadata_postfilter(runner, examples, config_name)


def evaluate_self_query(
    runner: SelfQueryRunner,
    examples: list[QAExample],
    config_name: str,
) -> tuple[list[dict], dict]:
    return evaluate_metadata_postfilter(runner, examples, config_name)


# ── Summary printing ──────────────────────────────────────────────────────────

def _print_summary(name: str, agg: dict) -> None:
    bt = agg.get("by_type", {})
    para = bt.get("paraphrase", {})
    hn = bt.get("hard_negative", {})
    nov = bt.get("novel", {})

    log.info(
        "%s → F1=%.3f  hit=%.3f  FP=%.3f  p50=%.0fms  llm=%d",
        name, agg["f1"], agg["cache_hit_rate"], agg["false_positive_rate"],
        agg["latency_p50_ms"], agg["llm_calls"],
    )
    log.info(
        "  paraphrase: hit=%.3f FP=%.3f | hard_neg: hit=%.3f FP=%.3f | novel: hit=%.3f FP=%.3f",
        para.get("hit_rate", 0), para.get("fp_rate", 0),
        hn.get("hit_rate", 0), hn.get("fp_rate", 0),
        nov.get("hit_rate", 0), nov.get("fp_rate", 0),
    )


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cache comparison on MS MARCO Balanced")
    p.add_argument("--balanced-dir", default="cache/ms_marco")
    p.add_argument("--capacity", type=int, default=200)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--gptcache-threshold", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="openai_compat")
    p.add_argument("--model", default="gpt-4.1-mini")
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--encoder-type", default="local", choices=["local", "openai"])
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--embedding-model", default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url", default="https://api.openai.com/v1")
    p.add_argument("--db-cache", default=None)
    p.add_argument("--out", default="results/main_msmarco")
    p.add_argument("--configs", nargs="*", default=None,
                   help="Configs to run: gptcache_off gptcache_on vcache_static "
                        "vcache_verified gencache category_cache context_cache cortex "
                        "krites attrsc_off attrsc_static attrsc_adaptive. "
                        "Deprecated ablations: attrsc_adaptive_v0 "
                        "attrsc_adaptive_nowarmup attrsc_adaptive_v8. "
                        "Deprecated alias: attrsc_adaptive_v5→attrsc_adaptive.")
    p.add_argument("--phi-easy", type=float, default=0.85,
                   help="(deprecated, ignored) was phi_attr threshold for old adaptive mode")
    p.add_argument("--t-low", type=float, default=0.60,
                   help="(deprecated, ignored) was lower threshold for old adaptive mode")
    p.add_argument("--gencache-prompt-sim", type=float, default=0.8)
    p.add_argument("--gencache-output-sim", type=float, default=0.75)
    p.add_argument("--gencache-min-examples", type=int, default=4,
                   help="GenCache nu: exemplars required before CodeGenLLM (default 4)")
    p.add_argument("--gencache-gamma", type=float, default=0.5,
                   help="GenCache ValidLLM acceptance fraction gamma (default 0.5)")
    p.add_argument("--gencache-max-reflections", type=int, default=30,
                   help="GenCache CodeGenLLM retry limit rho (default 30)")
    p.add_argument("--judge-model", default="gpt-4.1-mini",
                   help="Judge model for Cortex and Krites")
    p.add_argument("--cortex-sim", type=float, default=0.9)
    p.add_argument("--krites-sigma-min", type=float, default=0.0)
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

    warmup_examples, test_examples = load_balanced_dataset(args.balanced_dir)

    all_configs = ["gptcache_off", "gptcache_on", "vcache_static", "vcache_verified",
                   "gencache", "category_cache", "context_cache", "cortex", "krites",
                   "attrsc_off", "attrsc_static", "attrsc_adaptive",
                   "attrsc_adaptive_v0", "attrsc_adaptive_nowarmup",
                   "attrsc_adaptive_v8"]
    default_configs = ["gptcache_off", "gptcache_on", "vcache_static", "vcache_verified",
                       "gencache", "category_cache", "context_cache", "cortex", "krites",
                       "attrsc_off", "attrsc_static", "attrsc_adaptive"]
    config_aliases = {"attrsc_adaptive_v5": "attrsc_adaptive"}
    if args.configs:
        active = {config_aliases.get(c, c) for c in args.configs}
    else:
        active = set(default_configs)
    unknown = sorted(active - set(all_configs))
    if unknown:
        raise ValueError(f"Unknown config(s): {unknown}. Valid choices: {all_configs}")
    log.info("Active configs: %s", sorted(active))

    # Build encoder + DB bundle
    encoder_cfg = EncoderConfig(
        encoder_type=args.encoder_type,
        text_model=args.text_model,
        embedding_model=args.embedding_model,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
    )
    llm_cfg = LLMConfig(
        backend=args.backend,
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )
    cache_cfg = CacheConfig(max_capacity=args.capacity)

    bundle = build_pipeline(
        encoder_cfg=encoder_cfg,
        llm_cfg=llm_cfg,
        cache_cfg=cache_cfg,
        decomp_llm_cfg=llm_cfg,
        enrich_docs=True,
    )
    bundle.pipeline.write_back = False

    seed_db_from_examples(
        bundle.db, bundle.text_enc, warmup_examples + test_examples,
        enricher=bundle.enricher,
        db_cache_path=args.db_cache,
    )
    log.info("ContentDB: %d docs", len(bundle.db))

    dense_retriever = DenseRetriever(db=bundle.db, encoder=bundle.text_enc)
    gen_llm = bundle.pipeline.gen_llm
    warmup_pairs = [
        (ex.question, ex.answers[0])
        for ex in warmup_examples
        if ex.answers and ex.answers[0]
    ]

    judge_llm = None
    if any(c in active for c in ("cortex", "krites")):
        from attrhc.llm.base import build_llm

        judge_llm = build_llm(LLMConfig(
            backend=args.backend,
            model_id=args.judge_model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            seed=args.seed,
        ))

    # ── Warmup: gold injection (no LLM) ──────────────────────────────────────
    log.info("Warming up with gold injection for %d questions ...", len(warmup_examples))

    gptcache: GPTCacheWrapper | None = None
    if "gptcache_on" in active or "gptcache_off" in active:
        gptcache = GPTCacheWrapper(
            capacity=args.capacity, threshold=args.gptcache_threshold,
        )
        if "gptcache_on" in active:
            for ex in warmup_examples:
                gold = ex.answers[0] if ex.answers else ""
                if gold:
                    gptcache.insert(ex.question, gold)
            log.info("GPTCache: %d warmup entries (threshold=%.2f)",
                     gptcache.size, args.gptcache_threshold)

    vcache_static: VCacheWrapper | None = None
    if "vcache_static" in active:
        vcache_static = VCacheWrapper(
            capacity=args.capacity,
            policy="static",
            threshold=args.gptcache_threshold,
            model_name=args.text_model,
        )
        for ex in warmup_examples:
            gold = ex.answers[0] if ex.answers else ""
            if gold:
                vcache_static.insert(ex.question, gold)
        log.info("vCache static: %d warmup entries (threshold=%.2f)",
                 vcache_static.size, args.gptcache_threshold)

    vcache_verified: VCacheWrapper | None = None
    if "vcache_verified" in active:
        vcache_verified = VCacheWrapper(
            capacity=args.capacity,
            policy="verified",
            delta=0.02,
            model_name=args.text_model,
        )
        for ex in warmup_examples:
            gold = ex.answers[0] if ex.answers else ""
            if gold:
                vcache_verified.insert(ex.question, gold)
        log.info("vCache verified: %d warmup entries (delta=0.02)",
                 vcache_verified.size)

    gencache: GenCacheWrapper | None = None
    if "gencache" in active:
        gencache = GenCacheWrapper(
            capacity=args.capacity,
            prompt_sim=args.gencache_prompt_sim,
            output_sim=args.gencache_output_sim,
            codegen_llm=gen_llm,
            valid_llm=gen_llm,
            min_examples=args.gencache_min_examples,
            validation_threshold=args.gencache_gamma,
            max_reflections=args.gencache_max_reflections,
        )
        for question, answer in warmup_pairs:
            gencache.insert(question, answer)
        log.info(
            "GenCache: %d warmup entries, %d clusters, %d validated programs "
            "(CodeGenLLM calls=%d, ValidLLM calls=%d)",
            gencache.size,
            gencache._db.n_clusters,
            gencache.n_programs,
            gencache.codegen_calls,
            gencache.validation_calls,
        )

    category_cache: CategoryCacheWrapper | None = None
    if "category_cache" in active:
        category_cache = CategoryCacheWrapper(
            capacity=args.capacity,
            threshold=args.gptcache_threshold,
        )
        for ex in warmup_examples:
            if ex.answers and ex.answers[0]:
                category_cache.insert(
                    ex.question,
                    ex.answers[0],
                    category=ex.meta.get("domain", "default"),
                )
        log.info("CategoryCache: %d warmup entries", category_cache.size)

    context_cache: ContextCacheWrapper | None = None
    if "context_cache" in active:
        context_cache = ContextCacheWrapper(
            capacity=args.capacity,
            threshold=args.gptcache_threshold,
        )
        for question, answer in warmup_pairs:
            context_cache.insert(question, answer)
        log.info("ContextCache: %d warmup entries", context_cache.size)

    cortex: CortexWrapper | None = None
    if "cortex" in active:
        cortex = CortexWrapper(
            capacity=args.capacity,
            sim_threshold=args.cortex_sim,
            judge_llm=judge_llm,
        )
        for question, answer in warmup_pairs:
            cortex.insert(question, answer)
        log.info("Cortex: %d warmup entries", cortex.size)

    krites: KritesWrapper | None = None
    if "krites" in active:
        dynamic_budget = min(200, max(1, args.capacity // 2))
        static_budget = max(0, args.capacity - dynamic_budget)
        krites = KritesWrapper(
            capacity=dynamic_budget,
            threshold=args.gptcache_threshold,
            sigma_min=args.krites_sigma_min,
        )
        for question, answer in warmup_pairs[:static_budget]:
            krites.insert_static(question, answer)
        log.info(
            "Krites: %d static warmup entries + dynamic budget %d",
            len(krites._static),
            dynamic_budget,
        )

    # AttrSC (static and adaptive share the same cache + decomposer)
    attrsc_cache: AttrSC | None = None
    attrhc_decomposer: RuleBasedDecomposer | None = None
    if "attrsc_static" in active or "attrsc_adaptive_v0" in active:
        attrsc_cache = AttrSC(max_capacity=args.capacity)
        attrhc_decomposer = RuleBasedDecomposer()
        n_injected = _inject_warmup_attrhc(
            attrsc_cache, attrhc_decomposer, bundle.text_enc, warmup_examples,
        )
        log.info("AttrSC: %d warmup entries injected", n_injected)

    # ── Run experiments ───────────────────────────────────────────────────────
    summary: dict[str, dict] = {}

    if "gptcache_off" in active:
        log.info("=== gptcache_off ===")
        runner = GPTCacheRunner(dense_retriever, gen_llm, cache=None, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_gptcache, runner, test_examples,
                                          "gptcache_off", out_dir)
        summary["gptcache_off"] = agg
        _print_summary("gptcache_off", agg)

    if "gptcache_on" in active:
        log.info("=== gptcache_on ===")
        runner = GPTCacheRunner(dense_retriever, gen_llm, cache=gptcache, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_gptcache, runner, test_examples,
                                          "gptcache_on", out_dir)
        summary["gptcache_on"] = agg
        _print_summary("gptcache_on", agg)

    if "vcache_static" in active:
        log.info("=== vcache_static ===")
        runner = VCacheStaticRunner(dense_retriever, gen_llm,
                                    cache=vcache_static, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_vcache, runner, test_examples,
                                          "vcache_static", out_dir)
        summary["vcache_static"] = agg
        _print_summary("vcache_static", agg)

    if "vcache_verified" in active:
        log.info("=== vcache_verified ===")
        runner = VCacheVerifiedRunner(dense_retriever, gen_llm,
                                      cache=vcache_verified, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_vcache_verified, runner, test_examples,
                                          "vcache_verified", out_dir)
        summary["vcache_verified"] = agg
        _print_summary("vcache_verified", agg)

    if "gencache" in active:
        log.info("=== gencache ===")
        runner = GenCacheRunner(dense_retriever, gen_llm, cache=gencache, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(
            evaluate_gencache, runner, test_examples, "gencache", out_dir,
        )
        summary["gencache"] = agg
        _print_summary("gencache", agg)

    if "category_cache" in active:
        log.info("=== category_cache ===")
        runner = CategoryCacheRunner(
            dense_retriever, gen_llm, cache=category_cache, top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(
            evaluate_category_cache, runner, test_examples, "category_cache", out_dir,
        )
        summary["category_cache"] = agg
        _print_summary("category_cache", agg)

    if "context_cache" in active:
        log.info("=== context_cache ===")
        runner = ContextCacheRunner(
            dense_retriever, gen_llm, cache=context_cache, top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(
            evaluate_context_cache, runner, test_examples, "context_cache", out_dir,
        )
        summary["context_cache"] = agg
        _print_summary("context_cache", agg)

    if "cortex" in active:
        log.info("=== cortex ===")
        runner = CortexRunner(dense_retriever, gen_llm, cache=cortex, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(
            evaluate_cortex, runner, test_examples, "cortex", out_dir,
        )
        summary["cortex"] = agg
        _print_summary("cortex", agg)

    if "krites" in active:
        log.info("=== krites ===")
        runner = KritesRunner(
            dense_retriever,
            gen_llm,
            cache=krites,
            judge_llm=judge_llm,
            top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(
            evaluate_krites, runner, test_examples, "krites", out_dir,
        )
        summary["krites"] = agg
        _print_summary("krites", agg)

    if "attrsc_off" in active:
        log.info("=== attrsc_off ===")
        if attrhc_decomposer is None:
            attrhc_decomposer = RuleBasedDecomposer()
        runner = AttrSCOffRunner(
            pipeline=bundle.pipeline,
            decomposer=attrhc_decomposer,
            top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(
            evaluate_attrhc, runner, test_examples, "attrsc_off", out_dir,
        )
        summary["attrsc_off"] = agg
        _print_summary("attrsc_off", agg)

    if "attrsc_static" in active:
        log.info("=== attrsc_static ===")
        runner = AttrSCStaticRunner(
            dense_retriever, gen_llm,
            cache=attrsc_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            cosine_threshold=args.gptcache_threshold,
            top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(
            lambda r, exs, cfg: evaluate_attrhc(r, exs, cfg),
            runner, test_examples, "attrsc_static", out_dir,
        )
        summary["attrsc_static"] = agg
        _print_summary("attrsc_static", agg)

    if "attrsc_adaptive_v0" in active:
        log.info("=== attrsc_adaptive_v0 (DEPRECATED: online learner + AEJ) ===")
        if attrhc_decomposer is None:
            attrhc_decomposer = RuleBasedDecomposer()
        adaptive_cache = AttrSC(max_capacity=args.capacity)
        n_inj = _inject_warmup_attrhc(
            adaptive_cache, attrhc_decomposer, bundle.text_enc, warmup_examples,
        )
        log.info("AttrSC-adaptive: %d warmup entries injected", n_inj)
        runner = AttrSCAdaptiveRunner(
            dense_retriever, gen_llm,
            cache=adaptive_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            fallback_threshold=args.gptcache_threshold,
            top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(
            evaluate_attrhc, runner, test_examples, "attrsc_adaptive_v0", out_dir,
        )
        summary["attrsc_adaptive_v0"] = agg
        _print_summary("attrsc_adaptive_v0", agg)

    if "attrsc_adaptive_nowarmup" in active:
        log.info("=== attrsc_adaptive_nowarmup ===")
        if attrhc_decomposer is None:
            attrhc_decomposer = RuleBasedDecomposer()
        adaptive_nw_cache = AttrSC(max_capacity=args.capacity)
        runner = AttrSCAdaptiveRunner(
            dense_retriever, gen_llm,
            cache=adaptive_nw_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            fallback_threshold=args.gptcache_threshold,
            top_k=args.top_k,
            write_back=True,
        )
        rows, agg = _run_with_checkpoint(
            evaluate_attrhc, runner, test_examples, "attrsc_adaptive_nowarmup", out_dir,
        )
        summary["attrsc_adaptive_nowarmup"] = agg
        _print_summary("attrsc_adaptive_nowarmup", agg)

    if "attrsc_adaptive_v8" in active:
        log.info("=== attrsc_adaptive_v8 ===")
        if attrhc_decomposer is None:
            attrhc_decomposer = RuleBasedDecomposer()
        v8_cache = AttrSC(max_capacity=args.capacity)
        v8_learner = PerEntryOnlineLearnerV8()
        _inject_warmup_with_calibration_v8(
            v8_cache, attrhc_decomposer, bundle.text_enc,
            warmup_examples, v8_learner,
        )
        log.info("AttrSC-adaptive-v8: %d warmup entries injected", len(v8_cache.entries))
        runner = AttrSCAdaptiveV8Runner(
            dense_retriever, gen_llm,
            cache=v8_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            fallback_threshold=args.gptcache_threshold,
            top_k=args.top_k,
            learner=v8_learner,
        )
        rows, agg = _run_with_checkpoint(
            evaluate_attrhc_v8, runner, test_examples, "attrsc_adaptive_v8", out_dir,
        )
        summary["attrsc_adaptive_v8"] = agg
        _print_summary("attrsc_adaptive_v8", agg)

    if "attrsc_adaptive" in active:
        log.info("=== attrsc_adaptive (closed-form τ(e,q); v5 primary) ===")
        if attrhc_decomposer is None:
            attrhc_decomposer = RuleBasedDecomposer()
        v5_cache = AttrSC(max_capacity=args.capacity)
        n_inj = _inject_warmup_attrhc(
            v5_cache, attrhc_decomposer, bundle.text_enc, warmup_examples,
        )
        log.info("AttrSC-adaptive: %d warmup entries injected", n_inj)
        runner_v5 = AttrSCAdaptiveV5Runner(
            dense_retriever, gen_llm,
            cache=v5_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(
            evaluate_attrhc_v5, runner_v5, test_examples, "attrsc_adaptive", out_dir,
        )
        summary["attrsc_adaptive"] = agg
        _print_summary("attrsc_adaptive", agg)

    # ── Save summary ──────────────────────────────────────────────────────────
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    log.info("Summary saved to %s/summary.json", out_dir)


if __name__ == "__main__":
    main()
