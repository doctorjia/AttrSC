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
    python -m experiments.exp_msmarco_repeat \
        --paraphrase-file cache/msmarco_repeat_100x400.jsonl \
        --n-test-per-question 20 \
        --backend openai_compat --model gpt-4.1-mini \
        --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \
        --encoder-type openai --embedding-model text-embedding-3-small \
        --embedding-api-key-env OPENAI_API_KEY \
        --db-cache cache/msmarco_enriched.pkl \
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
from attrhc.utils import ensure_dir, set_seed

from data_pipeline.common import QAExample
from experiments.common import (
    build_pipeline,
    direct_inject_warmup,
    generate_warmup_answers,
    inject_llm_warmup,
    seed_db_from_examples,
)
from experiments.gptcache_wrapper import GPTCacheWrapper
from baselines.cachecraft.chunk_cache import ChunkCache
from baselines.cachecraft.pipeline import CacheCraftRAGPipeline
from baselines.vcache import VCacheWrapper

log = logging.getLogger("exp_msmarco_repeat")


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def _load_checkpoint(out_file: "Path") -> list[dict]:
    """Load existing per-query rows from a checkpoint JSONL file."""
    import json
    from pathlib import Path
    out_file = Path(out_file)
    if not out_file.exists():
        return []
    rows = []
    with open(out_file) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def _append_checkpoint(out_file: "Path", rows: list[dict]) -> None:
    """Append new rows to a checkpoint JSONL file (creates if missing)."""
    import json
    from pathlib import Path
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "a") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _run_with_checkpoint(evaluate_fn, runner_or_pipeline, examples, config_name, out_dir, *extra_args):
    """Run evaluate_fn with checkpoint support.

    If out_dir/{config_name}_per_query.jsonl already has N rows, skip the
    first N examples and append only the remaining results.
    Always returns (all_rows, aggregate) over the full example set.
    """
    out_file = out_dir / f"{config_name}_per_query.jsonl"
    existing = _load_checkpoint(out_file)
    n_done = len(existing)

    if n_done >= len(examples):
        log.info("[%s] Already complete (%d/%d). Loading from checkpoint.",
                 config_name, n_done, len(examples))
        return existing, _aggregate(existing)

    if n_done > 0:
        log.info("[%s] Resuming from row %d / %d.", config_name, n_done, len(examples))

    remaining = examples[n_done:]
    new_rows, _ = evaluate_fn(runner_or_pipeline, remaining, config_name, *extra_args)
    _append_checkpoint(out_file, new_rows)

    all_rows = existing + new_rows
    return all_rows, _aggregate(all_rows)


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
    groups: dict[str, dict] = {}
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
        original_examples.append(QAExample(
            qid=qid,
            question=data["question"],
            answers=data["answers"],
        ))
        sorted_paras = sorted(data["paraphrases"], key=lambda x: x[0])
        for idx, para_text in sorted_paras[:n_test_per_question]:
            test_examples.append(QAExample(
                qid=f"{qid}_para{idx}",
                question=para_text,
                answers=data["answers"],
                meta={"original_qid": qid, "para_idx": idx},
            ))

    return original_examples, test_examples


# ── Evaluation helpers ────────────────────────────────────────────────────────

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
        "prefix_hit_rate_mean": round(
            sum(r.get("prefix_hit_rate", 0) for r in valid) / max(nv, 1), 4),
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


class VCacheRunner:
    """Like GPTCacheRunner but passes gold_answer to lookup() for vCache online learning."""

    def __init__(self, retriever, llm, cache: VCacheWrapper, top_k: int = 8) -> None:
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.top_k = top_k

    def run(self, query: str, gold_answer: str = "") -> dict:
        t0 = time.time()
        cached = self.cache.lookup(query, gold_answer=gold_answer)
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


def evaluate_vcache(runner: VCacheRunner, examples: list[QAExample], config_name: str):
    rows = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = runner.run(ex.question, gold_answer=gold)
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
    p.add_argument("--capacity", type=int, default=200,
                   help="Cache capacity (default 200, covers 100 warmup + 100 buffer)")
    p.add_argument("--top-k",   type=int, default=8)
    p.add_argument("--gptcache-threshold", type=float, default=0.85)
    p.add_argument("--omega-threshold",    type=float, default=0.70)
    p.add_argument("--hit-threshold",      type=float, default=0.87)
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--backend",     default="openai_compat")
    p.add_argument("--model",       default="gpt-4.1-mini")
    p.add_argument("--base-url",    default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--encoder-type", default="local", choices=["local", "openai"],
                   help="Embedding encoder type. Default 'local' (BAAI/bge-base-en-v1.5, 768d) "
                        "matches GPTCache ONNX dimension for fair comparison.")
    p.add_argument("--text-model",   default="BAAI/bge-base-en-v1.5")
    p.add_argument("--embedding-model",       default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url",    default="https://api.openai.com/v1")
    p.add_argument("--db-cache", default=None)
    p.add_argument("--out",      default="results/exp_msmarco_repeat")
    p.add_argument("--vcache-delta", type=float, default=0.02,
                   help="Error-rate bound for vCache verified policy (default 0.02 → FP ≤ 2%%)")
    p.add_argument("--configs", nargs="*", default=None,
                   help="Subset of configs to run (default: all 8)")
    p.add_argument("--use-attr-index", action="store_true", default=False,
                   help="Build AttributeIndex from ContentDB and use for decomposition. "
                        "Disabled by default: MS MARCO questions have no proper named entities, "
                        "so attr_index noun-chunk matching produces spurious entity hard-gate "
                        "constraints that block semantically equivalent paraphrases.")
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

    if args.use_attr_index:
        attr_index = AttributeIndex()
        attr_index.build_from_db(bundle.db)
        log.info("AttributeIndex: %d keywords", len(attr_index))
    else:
        attr_index = None
        log.info("AttributeIndex: disabled (use --use-attr-index to enable)")

    bundle.pipeline.decomposer = RuleBasedDecomposer(attr_index=attr_index)
    bundle.pipeline.use_two_tier_lookup = True
    bundle.pipeline.omega_threshold = args.omega_threshold
    log.info("AttrHC: RuleBasedDecomposer + two-tier lookup (omega=%.2f)", args.omega_threshold)

    # ── Generate warmup answers via LLM (once, shared across all caches) ────────
    warmup_cache_file = out_dir / "warmup_answers.json"
    dense_retriever_for_warmup = DenseRetriever(db=bundle.db, encoder=bundle.text_enc)
    gen_llm = bundle.pipeline.gen_llm
    warmup_answers = generate_warmup_answers(
        retriever=dense_retriever_for_warmup,
        gen_llm=gen_llm,
        examples=original_examples,
        top_k=args.top_k,
        cache_path=warmup_cache_file,
    )

    # ── Warmup AttrHC ─────────────────────────────────────────────────────────────
    log.info("Warming AttrHC cache with %d original questions (LLM answers)...", len(original_examples))
    n_injected = inject_llm_warmup(bundle.pipeline, original_examples, warmup_answers, confidence=0.85)
    log.info("AttrHC cache: %d entries", n_injected)

    # ── Warmup GPTCache ───────────────────────────────────────────────────────────
    log.info("Warming GPTCache with %d original questions...", len(original_examples))
    gptcache = GPTCacheWrapper(capacity=args.capacity, threshold=args.gptcache_threshold)
    for ex in original_examples:
        ans = warmup_answers.get(ex.qid, "")
        if ans:
            gptcache.insert(ex.question, ans)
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
                   "attrhc_off", "attrhc_on",
                   "vcache_verified_on", "vcache_static_on"]
    active = set(args.configs) if args.configs else set(all_configs)

    # ── Warmup vCache (only if needed) ────────────────────────────────────────
    vcache_verified: VCacheWrapper | None = None
    vcache_static:   VCacheWrapper | None = None
    if "vcache_verified_on" in active or "vcache_static_on" in active:
        log.info("Warming vCache with %d original questions...", len(original_examples))
        vcache_verified = VCacheWrapper(
            capacity=args.capacity, policy="verified", delta=args.vcache_delta,
            model_name=args.text_model,
        )
        vcache_static = VCacheWrapper(
            capacity=args.capacity, policy="static", threshold=args.gptcache_threshold,
            model_name=args.text_model,
        )
        for ex in original_examples:
            ans = warmup_answers.get(ex.qid, "")
            if ans:
                vcache_verified.insert(ex.question, ans)
                vcache_static.insert(ex.question, ans)
        log.info("vCache verified: %d entries (delta=%.3f)",
                 vcache_verified.size, args.vcache_delta)
        log.info("vCache static:   %d entries (threshold=%.2f)",
                 vcache_static.size, args.gptcache_threshold)
    summary: dict[str, dict] = {}

    # ── Run experiments ───────────────────────────────────────────────────────
    if "gptcache_off" in active:
        log.info("=== Running: gptcache_off ===")
        rows, agg = _run_with_checkpoint(evaluate_gptcache, runner_off, test_examples, "gptcache_off", out_dir)
        summary["gptcache_off"] = agg
        log.info("gptcache_off  → EM=%.3f F1=%.3f lat_p50=%.0fms",
                 agg["em"], agg["f1"], agg["latency_p50_ms"])

    if "gptcache_on" in active:
        log.info("=== Running: gptcache_on ===")
        rows, agg = _run_with_checkpoint(evaluate_gptcache, runner_on, test_examples, "gptcache_on", out_dir)
        summary["gptcache_on"] = agg
        log.info("gptcache_on   → EM=%.3f F1=%.3f hit=%.3f FP=%.3f lat_p50=%.0fms",
                 agg["em"], agg["f1"], agg["cache_hit_rate"], agg["false_positive_rate"],
                 agg["latency_p50_ms"])

    if "cachecraft_off" in active:
        log.info("=== Running: cachecraft_off ===")
        rows, agg = _run_with_checkpoint(evaluate_cachecraft, cc_off, test_examples, "cachecraft_off", out_dir)
        summary["cachecraft_off"] = agg
        log.info("cachecraft_off → EM=%.3f F1=%.3f lat_p50=%.0fms",
                 agg["em"], agg["f1"], agg["latency_p50_ms"])

    if "cachecraft_on" in active:
        log.info("=== Running: cachecraft_on ===")
        rows, agg = _run_with_checkpoint(evaluate_cachecraft, cc_on, test_examples, "cachecraft_on", out_dir)
        summary["cachecraft_on"] = agg
        log.info("cachecraft_on  → EM=%.3f F1=%.3f lat_p50=%.0fms",
                 agg["em"], agg["f1"], agg["latency_p50_ms"])

    if "attrhc_off" in active:
        log.info("=== Running: attrhc_off ===")
        bundle.pipeline.cache_mode = CacheMode.DISABLED
        bundle.pipeline.use_skyline_retrieval = True
        rows, agg = _run_with_checkpoint(evaluate_attrhc, bundle.pipeline, test_examples, "attrhc_off", out_dir)
        summary["attrhc_off"] = agg
        log.info("attrhc_off    → EM=%.3f F1=%.3f lat_p50=%.0fms "
                 "(decomp=%.0f retrieve=%.0f gen=%.0f)",
                 agg["em"], agg["f1"], agg["latency_p50_ms"],
                 agg["decomp_ms_mean"], agg["retrieve_ms_mean"], agg["generate_ms_mean"])

    if "attrhc_on" in active:
        log.info("=== Running: attrhc_on ===")
        bundle.pipeline.cache_mode = CacheMode.ENABLED
        bundle.pipeline.use_skyline_retrieval = True
        rows, agg = _run_with_checkpoint(evaluate_attrhc, bundle.pipeline, test_examples, "attrhc_on", out_dir)
        summary["attrhc_on"] = agg
        log.info("attrhc_on     → EM=%.3f F1=%.3f hit=%.3f FP=%.3f lat_p50=%.0fms pq_hit=%.3f",
                 agg["em"], agg["f1"], agg["cache_hit_rate"], agg["false_positive_rate"],
                 agg["latency_p50_ms"], agg["per_question_hit_rate"])

    if "vcache_verified_on" in active and vcache_verified is not None:
        log.info("=== Running: vcache_verified_on ===")
        runner = VCacheRunner(dense_retriever, gen_llm, cache=vcache_verified, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_vcache, runner, test_examples, "vcache_verified_on", out_dir)
        summary["vcache_verified_on"] = agg
        log.info("vcache_verified → EM=%.3f F1=%.3f hit=%.3f FP=%.3f lat_p50=%.0fms",
                 agg["em"], agg["f1"], agg["cache_hit_rate"], agg["false_positive_rate"],
                 agg["latency_p50_ms"])

    if "vcache_static_on" in active and vcache_static is not None:
        log.info("=== Running: vcache_static_on ===")
        runner = VCacheRunner(dense_retriever, gen_llm, cache=vcache_static, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_vcache, runner, test_examples, "vcache_static_on", out_dir)
        summary["vcache_static_on"] = agg
        log.info("vcache_static   → EM=%.3f F1=%.3f hit=%.3f FP=%.3f lat_p50=%.0fms",
                 agg["em"], agg["f1"], agg["cache_hit_rate"], agg["false_positive_rate"],
                 agg["latency_p50_ms"])

    # ── Write + print summary ─────────────────────────────────────────────────
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("Summary → %s", summary_path)
    _print_table(summary)


def _print_table(summary: dict[str, dict]) -> None:
    order = ["gptcache_off", "gptcache_on", "cachecraft_off", "cachecraft_on",
             "attrhc_off", "attrhc_on",
             "vcache_verified_on", "vcache_static_on"]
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
