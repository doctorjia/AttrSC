"""Experiment: GPTCache vs CacheCraft vs AttrHC on MS MARCO.

Six configurations compared on the same ContentDB and LLM:

  gptcache_off    — Dense cosine RAG, no cache (pure baseline)
  gptcache_on     — GPTCache (cosine threshold) + cosine RAG on miss
  cachecraft_off  — Dense cosine RAG, natural chunk order (no KV-cache opt)
  cachecraft_on   — Dense cosine RAG, canonical chunk order (CacheCraft reorder)
  attrhc_off      — Pareto skyline RAG, no cache (all queries decomposed)
  attrhc_on       — AttrHC three-signal cache + skyline RAG on miss

Warmup (500 queries): gold answers direct-injected into GPTCache and AttrHC.
                      CacheCraft warmup requires vLLM; skipped with external API.
Test   (500 queries): caches are static (write_back=False).

NOTE on CacheCraft with external API (gpt-4.1-mini):
  The KV-cache prefix reuse speedup is a server-side vLLM feature.
  With OpenAI API, prefix_hit_rate=0 and latency reduction is not observable.
  What IS measured: how canonical chunk ordering affects answer quality (EM/F1).

Reported metrics per config:
  EM, F1                    — answer quality
  cache_hit_rate            — fraction of queries served from cache (0 for CacheCraft)
  false_positive_rate       — of cache hits, fraction where F1 < 0.5
  latency p50 / p95 (ms)   — end-to-end wall time
  prefix_hit_rate           — vLLM KV-cache hit rate (CacheCraft only; 0 with API)
  decomp_ms / retrieve_ms / generate_ms — latency breakdown

Usage:
    python -m experiments.exp_msmarco_cache_comparison \\
        --limit 1000 --warmup 500 \\
        --backend openai_compat --model gpt-4.1-mini \\
        --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --encoder-type openai --embedding-model text-embedding-3-small \\
        --embedding-api-key-env OPENAI_API_KEY \\
        --db-cache cache/msmarco_enriched.pkl \\
        --out results/exp_msmarco_cache_comparison
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.metrics import exact_match, f1_score
from attrhc.rag.pipeline import CacheMode
from attrhc.rag.prompts import GEN_SYSTEM, GEN_USER_TMPL
from attrhc.retrieval import DenseRetriever
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from data_pipeline.common import build_loader, take
from experiments.common import (
    build_pipeline,
    direct_inject_warmup,
    seed_db_from_examples,
)
from experiments.gptcache_wrapper import GPTCacheWrapper
from baselines.cachecraft.chunk_cache import ChunkCache
from baselines.cachecraft.pipeline import CacheCraftRAGPipeline

log = logging.getLogger("exp_msmarco_cache_comparison")


# ─────────────────────────────────────────────────────────────────────────────
# GPTCache RAG runner
# ─────────────────────────────────────────────────────────────────────────────

class GPTCacheRunner:
    """Dense cosine RAG with an optional GPTCache semantic cache layer.

    When cache=None acts as the 'gptcache_off' baseline (pure RAG).
    When cache is provided, checks the semantic cache first; falls back
    to dense retrieval + LLM on a miss.
    """

    def __init__(
        self,
        retriever: DenseRetriever,
        llm,
        cache: GPTCacheWrapper | None,
        top_k: int = 8,
    ) -> None:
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
                return {
                    "answer": answer,
                    "state": "cache_hit",
                    "hit": True,
                    "hit_score": round(score, 4),
                    "latency_ms": (time.time() - t0) * 1000.0,
                    "llm_called": False,
                    "retrieve_ms": 0.0,
                    "generate_ms": 0.0,
                }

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
        answer = resp.text.strip()

        return {
            "answer": answer,
            "state": "cache_miss",
            "hit": False,
            "hit_score": 0.0,
            "latency_ms": (time.time() - t0) * 1000.0,
            "llm_called": True,
            "retrieve_ms": round(retrieve_ms, 1),
            "generate_ms": round(generate_ms, 1),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────────────────────────────────────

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
    return {
        "n": n,
        "n_valid": nv,
        "em":   round(sum(r.get("em",  0) for r in valid) / max(nv, 1), 4),
        "f1":   round(sum(r.get("f1",  0) for r in valid) / max(nv, 1), 4),
        "cache_hit_rate":      round(len(hits) / max(nv, 1), 4),
        "false_positive_rate": round(len(fp) / max(len(hits), 1), 4) if hits else 0.0,
        "latency_p50_ms": _percentile(lats, 50),
        "latency_p95_ms": _percentile(lats, 95),
        "llm_calls": sum(1 for r in valid if r.get("llm_called", True)),
        # Timing breakdown averages (ms) — may be 0 for GPTCache configs
        "decomp_ms_mean":    round(sum(r.get("decomp_ms",    0) for r in valid) / max(nv, 1), 1),
        "retrieve_ms_mean":  round(sum(r.get("retrieve_ms",  0) for r in valid) / max(nv, 1), 1),
        "generate_ms_mean":  round(sum(r.get("generate_ms",  0) for r in valid) / max(nv, 1), 1),
    }


def evaluate_gptcache(
    runner: GPTCacheRunner,
    examples,
    config_name: str,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = runner.run(ex.question)
            rows.append({
                "qid":        ex.qid,
                "query":      ex.question,
                "gold":       gold,
                "answer":     res["answer"],
                "state":      res["state"],
                "hit":        res["hit"],
                "hit_score":  res["hit_score"],
                "em":         exact_match(res["answer"], [gold]),
                "f1":         f1_score(res["answer"], [gold]),
                "latency_ms": round(res["latency_ms"], 1),
                "llm_called": res["llm_called"],
                "retrieve_ms": res["retrieve_ms"],
                "generate_ms": res["generate_ms"],
            })
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    return rows, _aggregate(rows)


def evaluate_attrhc(
    pipeline,
    examples,
    config_name: str,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = pipeline.run(ex.question)
            is_hit = res.state == "cache_all"
            rows.append({
                "qid":         ex.qid,
                "query":       ex.question,
                "gold":        gold,
                "answer":      res.answer,
                "state":       res.state,
                "hit":         is_hit,
                "hit_score":   0.0,
                "em":          exact_match(res.answer, [gold]),
                "f1":          f1_score(res.answer, [gold]),
                "latency_ms":  round(res.latency_ms, 1),
                "llm_called":  not is_hit,
                "decomp_ms":   round(res.decomp_time_ms, 1),
                "retrieve_ms": round(res.retrieve_time_ms, 1),
                "generate_ms": round(res.generate_time_ms, 1),
            })
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})
    return rows, _aggregate(rows)


def evaluate_cachecraft(
    pipeline: CacheCraftRAGPipeline,
    examples,
    config_name: str,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        try:
            res = pipeline.run(ex.question)
            rows.append({
                "qid":            ex.qid,
                "query":          ex.question,
                "gold":           gold,
                "answer":         res.answer,
                "state":          res.state,
                "hit":            False,   # CacheCraft never skips LLM
                "hit_score":      0.0,
                "em":             exact_match(res.answer, [gold]),
                "f1":             f1_score(res.answer, [gold]),
                "latency_ms":     round(res.latency_ms, 1),
                "llm_called":     True,
                "retrieve_ms":    res.retrieve_ms,
                "generate_ms":    res.generate_ms,
                "prefix_hit_rate": res.prefix_hit_rate,  # 0.0 without vLLM
            })
        except Exception as exc:
            log.warning("[%s] %s failed: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})

    valid = [r for r in rows if "error" not in r]
    nv = len(valid)
    lats = [r["latency_ms"] for r in valid if "latency_ms" in r]
    agg = {
        "n": len(rows),
        "n_valid": nv,
        "em":   round(sum(r.get("em",  0) for r in valid) / max(nv, 1), 4),
        "f1":   round(sum(r.get("f1",  0) for r in valid) / max(nv, 1), 4),
        "cache_hit_rate":      0.0,   # CacheCraft always calls LLM
        "false_positive_rate": 0.0,
        "latency_p50_ms": _percentile(lats, 50),
        "latency_p95_ms": _percentile(lats, 95),
        "llm_calls": nv,
        "decomp_ms_mean":   0.0,
        "retrieve_ms_mean": round(sum(r.get("retrieve_ms", 0) for r in valid) / max(nv, 1), 1),
        "generate_ms_mean": round(sum(r.get("generate_ms", 0) for r in valid) / max(nv, 1), 1),
        # CacheCraft-specific
        "prefix_hit_rate_mean": round(
            sum(r.get("prefix_hit_rate", 0) for r in valid) / max(nv, 1), 4
        ),
    }
    return rows, agg


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPTCache vs AttrHC on MS MARCO")
    p.add_argument("--limit",   type=int, default=1000, help="Total examples to load")
    p.add_argument("--warmup",  type=int, default=500,  help="Warmup queries (direct inject)")
    p.add_argument("--split",   default="validation",   help="MS MARCO split")
    p.add_argument("--capacity", type=int, default=600, help="Cache capacity for both systems")
    p.add_argument("--top-k",   type=int, default=8,    help="Retrieval top-k")

    # Cache thresholds
    p.add_argument("--gptcache-threshold", type=float, default=0.85,
                   help="GPTCache cosine similarity threshold (default 0.85)")
    p.add_argument("--hit-threshold", type=float, default=0.87,
                   help="AttrHC three-signal hit threshold (default 0.87)")
    p.add_argument("--omega-threshold", type=float, default=0.70,
                   help="Two-tier lookup plateau cosine threshold (default 0.70)")
    p.add_argument("--theta-tau",   type=float, default=0.5)
    p.add_argument("--theta-omega", type=float, default=0.7)

    # LLM
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--backend",     default="ollama")
    p.add_argument("--model",       default="qwen2.5:7b-instruct")
    p.add_argument("--decomp-backend", default=None)
    p.add_argument("--decomp-model",   default=None)
    p.add_argument("--base-url",    default="http://127.0.0.1:11434/v1")
    p.add_argument("--api-key-env", default="OLLAMA_API_KEY")

    # Encoder
    p.add_argument("--encoder-type", default="local", choices=["local", "openai"])
    p.add_argument("--text-model",   default="BAAI/bge-base-en-v1.5")
    p.add_argument("--embedding-model",       default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url",    default="https://api.openai.com/v1")

    p.add_argument("--db-cache", default=None, help="Path to persist enriched ContentDB (.pkl)")
    p.add_argument("--out",      default="results/exp_msmarco_cache_comparison")
    p.add_argument("--configs",  nargs="*", default=None,
                   help="Subset to run: gptcache_off gptcache_on cachecraft_off cachecraft_on attrhc_off attrhc_on")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out)
    ensure_dir(out_dir)

    # ── Build shared AttrHC infrastructure ──────────────────────────────────
    encoder_cfg = EncoderConfig(
        text_model=args.text_model,
        encoder_type=args.encoder_type,
        embedding_model=args.embedding_model,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
    )
    cache_cfg = CacheConfig(
        max_capacity=args.capacity,
        theta_tau=args.theta_tau,
        theta_omega=args.theta_omega,
    )
    llm_cfg = LLMConfig(
        backend=args.backend,
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )
    decomp_cfg = LLMConfig(
        backend=args.decomp_backend or args.backend,
        model_id=args.decomp_model or args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )

    # enrich_docs=True so SkylineRetriever can use typed phi scores
    bundle = build_pipeline(
        encoder_cfg=encoder_cfg,
        cache_cfg=cache_cfg,
        llm_cfg=llm_cfg,
        decomp_llm_cfg=decomp_cfg,
        enrich_docs=True,
    )
    bundle.pipeline.top_k = args.top_k
    bundle.pipeline.hit_threshold = args.hit_threshold
    bundle.pipeline.write_back = False  # static cache throughout test

    # ── Load data ────────────────────────────────────────────────────────────
    loader = build_loader("msmarco")
    all_examples = list(take(loader(split=args.split), args.limit))
    log.info("Loaded %d MS MARCO %s examples", len(all_examples), args.split)

    assert args.warmup < len(all_examples), (
        f"--warmup {args.warmup} >= total examples {len(all_examples)}"
    )
    warmup_examples = all_examples[:args.warmup]
    test_examples   = all_examples[args.warmup:]
    log.info("Warmup: %d | Test: %d", len(warmup_examples), len(test_examples))

    # ── Seed ContentDB (all passages, enriched) ──────────────────────────────
    log.info("Seeding ContentDB (this may take a while for large datasets)...")
    seed_db_from_examples(
        bundle.db,
        bundle.text_enc,
        all_examples,
        enricher=bundle.enricher,
        db_cache_path=args.db_cache,
    )
    log.info("ContentDB seeded: %d docs", len(bundle.db))

    # ── Switch AttrHC to rule-based decomposer + two-tier lookup ─────────────
    from attrhc.retrieval.attr_index import AttributeIndex
    from attrhc.decompose.rule_based import RuleBasedDecomposer

    attr_index = AttributeIndex()
    attr_index.build_from_db(bundle.db)
    log.info("AttributeIndex built: %d keywords", len(attr_index))

    bundle.pipeline.decomposer = RuleBasedDecomposer(attr_index=attr_index)
    bundle.pipeline.use_two_tier_lookup = True
    bundle.pipeline.omega_threshold = args.omega_threshold
    log.info(
        "AttrHC: RuleBasedDecomposer + two-tier lookup (omega_threshold=%.2f)",
        args.omega_threshold,
    )

    # ── Warmup AttrHC cache (direct inject gold answers) ─────────────────────
    log.info("Warming up AttrHC cache (%d queries)...", len(warmup_examples))
    n_injected = direct_inject_warmup(
        bundle.pipeline,
        warmup_examples,
        inject_count=len(warmup_examples),
        confidence=0.85,
    )
    log.info("AttrHC cache: %d entries injected", n_injected)

    # ── Warmup GPTCache (insert gold answers directly, no LLM) ───────────────
    log.info("Warming up GPTCache (%d queries)...", len(warmup_examples))
    gptcache = GPTCacheWrapper(capacity=args.capacity, threshold=args.gptcache_threshold)
    n_gpt_inserted = 0
    for ex in warmup_examples:
        gold = ex.answers[0] if ex.answers else ""
        if gold:
            gptcache.insert(ex.question, gold)
            n_gpt_inserted += 1
    log.info("GPTCache: %d entries inserted (threshold=%.2f)", n_gpt_inserted, args.gptcache_threshold)

    # ── Build GPTCache runners ────────────────────────────────────────────────
    dense_retriever = DenseRetriever(db=bundle.db, encoder=bundle.text_enc)
    gen_llm = bundle.pipeline.gen_llm

    runner_off = GPTCacheRunner(dense_retriever, gen_llm, cache=None,      top_k=args.top_k)
    runner_on  = GPTCacheRunner(dense_retriever, gen_llm, cache=gptcache,  top_k=args.top_k)

    # ── Build CacheCraft pipelines ────────────────────────────────────────────
    # CacheCraft warmup (KV-cache precompute) requires vLLM; skipped with API.
    chunk_cache = ChunkCache()
    cc_off = CacheCraftRAGPipeline(
        retriever=dense_retriever,
        llm=gen_llm,
        chunk_cache=chunk_cache,
        top_k=args.top_k,
        use_canonical_order=False,
        state_label="rag_base",
    )
    cc_on = CacheCraftRAGPipeline(
        retriever=dense_retriever,
        llm=gen_llm,
        chunk_cache=chunk_cache,
        top_k=args.top_k,
        use_canonical_order=True,
        state_label="cachecraft",
    )
    log.info("CacheCraft pipelines ready (prefix_hit_rate=0 with external API)")

    # ── Select active configs ─────────────────────────────────────────────────
    all_config_names = [
        "gptcache_off", "gptcache_on",
        "cachecraft_off", "cachecraft_on",
        "attrhc_off", "attrhc_on",
    ]
    active = set(args.configs) if args.configs else set(all_config_names)

    # ── Run experiments ───────────────────────────────────────────────────────
    summary: dict[str, dict] = {}

    if "gptcache_off" in active:
        log.info("=== Running: gptcache_off ===")
        rows, agg = evaluate_gptcache(runner_off, test_examples, "gptcache_off")
        write_jsonl(out_dir / "gptcache_off_per_query.jsonl", rows)
        summary["gptcache_off"] = agg
        log.info("gptcache_off  → EM=%.3f F1=%.3f lat_p50=%.0fms",
                 agg["em"], agg["f1"], agg["latency_p50_ms"])

    if "gptcache_on" in active:
        log.info("=== Running: gptcache_on ===")
        rows, agg = evaluate_gptcache(runner_on, test_examples, "gptcache_on")
        write_jsonl(out_dir / "gptcache_on_per_query.jsonl", rows)
        summary["gptcache_on"] = agg
        log.info("gptcache_on   → EM=%.3f F1=%.3f hit=%.3f FP=%.3f lat_p50=%.0fms",
                 agg["em"], agg["f1"], agg["cache_hit_rate"],
                 agg["false_positive_rate"], agg["latency_p50_ms"])

    if "cachecraft_off" in active:
        log.info("=== Running: cachecraft_off ===")
        rows, agg = evaluate_cachecraft(cc_off, test_examples, "cachecraft_off")
        write_jsonl(out_dir / "cachecraft_off_per_query.jsonl", rows)
        summary["cachecraft_off"] = agg
        log.info("cachecraft_off → EM=%.3f F1=%.3f lat_p50=%.0fms (retrieve=%.0f gen=%.0f)",
                 agg["em"], agg["f1"], agg["latency_p50_ms"],
                 agg["retrieve_ms_mean"], agg["generate_ms_mean"])

    if "cachecraft_on" in active:
        log.info("=== Running: cachecraft_on ===")
        rows, agg = evaluate_cachecraft(cc_on, test_examples, "cachecraft_on")
        write_jsonl(out_dir / "cachecraft_on_per_query.jsonl", rows)
        summary["cachecraft_on"] = agg
        log.info("cachecraft_on  → EM=%.3f F1=%.3f lat_p50=%.0fms prefix_hit=%.3f",
                 agg["em"], agg["f1"], agg["latency_p50_ms"],
                 agg["prefix_hit_rate_mean"])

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
        log.info("attrhc_on     → EM=%.3f F1=%.3f hit=%.3f FP=%.3f lat_p50=%.0fms",
                 agg["em"], agg["f1"], agg["cache_hit_rate"],
                 agg["false_positive_rate"], agg["latency_p50_ms"])

    # ── Write summary ─────────────────────────────────────────────────────────
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("Summary → %s", summary_path)

    # ── Print comparison table ────────────────────────────────────────────────
    _print_table(summary)


def _print_table(summary: dict[str, dict]) -> None:
    order = [
        "gptcache_off", "gptcache_on",
        "cachecraft_off", "cachecraft_on",
        "attrhc_off", "attrhc_on",
    ]
    WIDTH = 96
    print("\n" + "=" * WIDTH)
    print(f"{'Config':<18} {'EM':>6} {'F1':>6} {'HitRate':>8} {'FP-rate':>8} "
          f"{'P50ms':>7} {'P95ms':>7} {'LLMcalls':>9} {'PfxHit':>7}")
    print("-" * WIDTH)
    for name in order:
        if name not in summary:
            continue
        a = summary[name]
        hr   = a.get("cache_hit_rate", 0.0)
        fpr  = a.get("false_positive_rate", 0.0)
        llm  = a.get("llm_calls", a.get("n_valid", 0))
        n    = a.get("n_valid", 0)
        pfx  = a.get("prefix_hit_rate_mean", 0.0)
        print(
            f"{name:<18} {a['em']:>6.3f} {a['f1']:>6.3f} {hr:>8.3f} {fpr:>8.3f} "
            f"{a['latency_p50_ms']:>7.0f} {a['latency_p95_ms']:>7.0f} "
            f"{llm:>6}/{n:<3} {pfx:>7.3f}"
        )
    print("=" * WIDTH)
    print("HitRate  = fraction of queries served from cache (skips LLM)")
    print("FP-rate  = of cache hits, fraction where F1 < 0.5 (wrong answer)")
    print("LLMcalls = queries that required a live generation call")
    print("PfxHit   = vLLM KV-cache prefix hit rate (0.0 with external API)")
    print()

    # Latency breakdown (all configs)
    print(f"{'Config':<18} {'Decomp(ms)':>11} {'Retrieve(ms)':>13} {'Generate(ms)':>13}")
    print("-" * 60)
    for name in order:
        if name not in summary:
            continue
        a = summary[name]
        print(f"{name:<18} {a.get('decomp_ms_mean', 0):>11.0f} "
              f"{a.get('retrieve_ms_mean', 0):>13.0f} "
              f"{a.get('generate_ms_mean', 0):>13.0f}")
    print()


if __name__ == "__main__":
    main()
