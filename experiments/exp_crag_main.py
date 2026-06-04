"""Main experiment: AttrHC vs baselines on CRAG balanced dataset.

Reuses all runner classes and evaluation helpers from exp_msmarco_balanced;
only overrides data loading, pre-built ContentDB injection, and stratum names.

Three-stratum test set (cache/crag_balanced/test.jsonl):
  paraphrase (400)      — should hit, correct answer expected
  typed_hard_neg (150)  — different condition/entity/premise; should miss
  novel (150)           — multi-hop/set/post-processing; should miss

Warmup protocol: gold injection for all systems (no LLM generation).
ContentDB: pre-built from CRAG pages (cache/crag_enriched_local.pkl, 9703 docs).

Configs:
  gptcache_off       — Dense RAG baseline (no cache)
  gptcache_on        — GPTCache semantic threshold + RAG on miss
  vcache_static      — vCache HNSW + static threshold + RAG on miss
  vcache_verified    — vCache HNSW + online sigmoid + RAG on miss
  attrhc_off         — Pareto skyline RAG, no cache
  attrhc_static      — AttrHC two-tier, fixed cosine threshold
  attrhc_adaptive    — AttrHC two-tier + PerEntryOnlineLearner + AEJ feedback

Usage:
    python -m experiments.exp_crag_main \\
        --crag-dir  cache/crag_balanced \\
        --db-cache  cache/crag_enriched_local.pkl \\
        --backend   openai_compat --model gpt-4.1-mini \\
        --base-url  https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --out       results/exp_crag_main_v1
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.retrieval import ContentDB, DenseRetriever
from attrhc.cache import AttrHC
from attrhc.utils import ensure_dir, set_seed

from data_pipeline.common import QAExample
from experiments.common import build_pipeline
from experiments.gptcache_wrapper import GPTCacheWrapper
from baselines.vcache import VCacheWrapper

# Import all runner/eval/helper functions from the MS MARCO experiment —
# they are dataset-agnostic (operate on QAExample + stratum metadata).
from experiments.exp_msmarco_balanced import (
    _aggregate,
    _append_checkpoint,
    _build_attrhc_entry,
    _inject_warmup_attrhc,
    _load_checkpoint,
    _print_summary,
    AttrHCAdaptiveRunner,
    AttrHCOffRunner,
    AttrHCStaticRunner,
    evaluate_attrhc,
    evaluate_gencache,
    evaluate_gptcache,
    evaluate_vcache,
    evaluate_vcache_verified,
    GenCacheRunner,
    GPTCacheRunner,
    VCacheStaticRunner,
    VCacheVerifiedRunner,
)
from baselines.gencache import GenCacheWrapper

log = logging.getLogger("exp_crag_main")

# CRAG uses "typed_hard_neg"; override the stratum list used by _aggregate.
_CRAG_STRATA = ["paraphrase", "typed_hard_neg", "novel"]


def _aggregate_crag(rows: list[dict]) -> dict:
    """Like _aggregate() but with CRAG stratum names."""
    from experiments.exp_msmarco_balanced import _aggregate_stratum, _percentile
    valid = [r for r in rows if "error" not in r]
    nv = max(len(valid), 1)
    hits = [r for r in valid if r.get("hit", False)]
    fps = [r for r in hits if r.get("f1", 0.0) < 0.5]
    lats = [r["latency_ms"] for r in valid if "latency_ms" in r]
    by_type: dict[str, dict] = {}
    for t in _CRAG_STRATA:
        subset = [r for r in valid if r.get("type") == t]
        by_type[t] = _aggregate_stratum(subset)
    return {
        "n": len(rows),
        "n_valid": len(valid),
        "em": round(sum(r.get("em", 0) for r in valid) / nv, 4),
        "f1": round(sum(r.get("f1", 0) for r in valid) / nv, 4),
        "cache_hit_rate": round(len(hits) / nv, 4),
        "false_positive_rate": round(len(fps) / max(len(hits), 1), 4) if hits else 0.0,
        "latency_p50_ms": _percentile(lats, 50),
        "latency_p95_ms": _percentile(lats, 95),
        "llm_calls": sum(1 for r in valid if r.get("llm_called", True)),
        "by_type": by_type,
    }


def _print_summary_crag(name: str, agg: dict) -> None:
    bt = agg.get("by_type", {})
    para = bt.get("paraphrase", {})
    hn   = bt.get("typed_hard_neg", {})
    nov  = bt.get("novel", {})
    log.info(
        "%s → F1=%.3f  hit=%.3f  FP=%.3f  p50=%.0fms  llm=%d",
        name, agg["f1"], agg["cache_hit_rate"], agg["false_positive_rate"],
        agg["latency_p50_ms"], agg["llm_calls"],
    )
    log.info(
        "  para: hit=%.3f FP=%.3f | typed_hard_neg: hit=%.3f FP=%.3f | novel: hit=%.3f FP=%.3f",
        para.get("hit_rate", 0), para.get("fp_rate", 0),
        hn.get("hit_rate", 0),   hn.get("fp_rate", 0),
        nov.get("hit_rate", 0),  nov.get("fp_rate", 0),
    )


# ── Data loading ──────────────────────────────────────────────────────────────

def load_crag_dataset(crag_dir: str) -> tuple[list[QAExample], list[QAExample]]:
    d = Path(crag_dir)
    warmup: list[QAExample] = []
    with (d / "warmup.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            warmup.append(QAExample(
                qid=r["qid"],
                question=r["question"],
                answers=r["answers"],
                meta=r.get("meta", {}),
            ))

    test: list[QAExample] = []
    with (d / "test.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            test.append(QAExample(
                qid=r["qid"],
                question=r["question"],
                answers=r["answers"],
                meta={
                    "type": r.get("type", "unknown"),
                    "original_qid": r.get("original_qid", ""),
                    **r.get("meta", {}),
                },
            ))

    counts = {t: sum(1 for e in test if e.meta["type"] == t) for t in _CRAG_STRATA}
    log.info("CRAG dataset: %d warmup, %d test (%s)",
             len(warmup), len(test),
             "  ".join(f"{t}={counts[t]}" for t in _CRAG_STRATA))
    return warmup, test


# ── Checkpoint wrapper (same pattern as MS MARCO) ────────────────────────────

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
    return all_rows, _aggregate_crag(all_rows)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AttrHC main experiment on CRAG balanced dataset")
    p.add_argument("--crag-dir",  default="cache/crag_balanced",
                   help="Directory containing warmup.jsonl and test.jsonl")
    p.add_argument("--db-cache",  default="cache/crag_enriched_local.pkl",
                   help="Pre-built CRAG ContentDB pkl (required)")
    p.add_argument("--capacity",  type=int,   default=200)
    p.add_argument("--top-k",     type=int,   default=8)
    p.add_argument("--threshold", type=float, default=0.85,
                   help="Cosine threshold for GPTCache / vCache / AttrHC-static")
    p.add_argument("--seed",      type=int,   default=42)
    p.add_argument("--backend",   default="openai_compat")
    p.add_argument("--model",     default="gpt-4.1-mini")
    p.add_argument("--base-url",  default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--out",       default="results/exp_crag_main_v1")
    p.add_argument("--configs",   nargs="*", default=None,
                   help="Subset of configs to run (default: all). Choices: "
                        "gptcache_off gptcache_on vcache_static vcache_verified "
                        "attrhc_off attrhc_static attrhc_adaptive gencache")
    p.add_argument("--gencache-prompt-sim", type=float, default=0.8,
                   help="GenCache prompt similarity threshold (default 0.8)")
    p.add_argument("--gencache-output-sim", type=float, default=0.75,
                   help="GenCache output similarity threshold (default 0.75)")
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

    warmup_examples, test_examples = load_crag_dataset(args.crag_dir)

    all_configs = [
        "gptcache_off", "gptcache_on",
        "vcache_static", "vcache_verified",
        "attrhc_off", "attrhc_static", "attrhc_adaptive",
        "gencache",
    ]
    active = set(args.configs) if args.configs else set(all_configs)
    log.info("Active configs: %s", sorted(active))

    # ── Build pipeline bundle (encoder + LLM + empty DB) ─────────────────────
    encoder_cfg = EncoderConfig(text_model=args.text_model)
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
        enrich_docs=False,   # DB already enriched offline
    )
    bundle.pipeline.write_back = False

    # ── Load pre-built CRAG ContentDB ────────────────────────────────────────
    log.info("Loading pre-built ContentDB from %s ...", args.db_cache)
    prebuilt = ContentDB.load(args.db_cache)
    # Populate the bundle's DB (which retriever already holds a reference to)
    bundle.db.add_many(prebuilt._docs.values())
    log.info("ContentDB ready: %d docs", len(bundle.db))

    dense_retriever = DenseRetriever(db=bundle.db, encoder=bundle.text_enc)
    gen_llm = bundle.pipeline.gen_llm

    # ── Warmup: gold injection (no LLM) ──────────────────────────────────────
    log.info("Injecting %d gold warmup entries ...", len(warmup_examples))
    attrhc_decomposer = RuleBasedDecomposer()

    gptcache: GPTCacheWrapper | None = None
    if "gptcache_on" in active or "gptcache_off" in active:
        gptcache = GPTCacheWrapper(capacity=args.capacity, threshold=args.threshold)
    if "gptcache_on" in active:
        for ex in warmup_examples:
            gold = ex.answers[0] if ex.answers else ""
            if gold:
                gptcache.insert(ex.question, gold)
        log.info("GPTCache: %d warmup entries (threshold=%.2f)", gptcache.size, args.threshold)

    vcache_static: VCacheWrapper | None = None
    if "vcache_static" in active:
        vcache_static = VCacheWrapper(
            capacity=args.capacity, policy="static",
            threshold=args.threshold, model_name=args.text_model,
        )
        for ex in warmup_examples:
            gold = ex.answers[0] if ex.answers else ""
            if gold:
                vcache_static.insert(ex.question, gold)
        log.info("vCache static: %d warmup entries", vcache_static.size)

    vcache_verified: VCacheWrapper | None = None
    if "vcache_verified" in active:
        vcache_verified = VCacheWrapper(
            capacity=args.capacity, policy="verified",
            delta=0.02, model_name=args.text_model,
        )
        for ex in warmup_examples:
            gold = ex.answers[0] if ex.answers else ""
            if gold:
                vcache_verified.insert(ex.question, gold)
        log.info("vCache verified: %d warmup entries", vcache_verified.size)

    gencache_inst: GenCacheWrapper | None = None
    if "gencache" in active:
        log.info("Building GenCache (all-MiniLM-L6-v2, prompt_sim=%.2f, output_sim=%.2f) ...",
                 args.gencache_prompt_sim, args.gencache_output_sim)
        gencache_inst = GenCacheWrapper(
            capacity=args.capacity,
            prompt_sim=args.gencache_prompt_sim,
            output_sim=args.gencache_output_sim,
        )
        for ex in warmup_examples:
            gold = ex.answers[0] if ex.answers else ""
            if gold:
                gencache_inst.insert(ex.question, gold)
        log.info(
            "GenCache: %d entries in %d clusters",
            gencache_inst.size, gencache_inst._db.n_clusters,
        )

    attrhc_cache: AttrHC | None = None
    if any(c in active for c in ("attrhc_static", "attrhc_adaptive", "attrhc_off")):
        attrhc_cache = AttrHC(max_capacity=args.capacity)
        n_inj = _inject_warmup_attrhc(
            attrhc_cache, attrhc_decomposer, bundle.text_enc, warmup_examples,
        )
        log.info("AttrHC: %d warmup entries injected", n_inj)

    # ── Run experiments ───────────────────────────────────────────────────────
    summary: dict[str, dict] = {}

    if "gptcache_off" in active:
        log.info("=== gptcache_off ===")
        runner = GPTCacheRunner(dense_retriever, gen_llm, cache=None, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_gptcache, runner, test_examples,
                                          "gptcache_off", out_dir)
        summary["gptcache_off"] = agg
        _print_summary_crag("gptcache_off", agg)

    if "gptcache_on" in active:
        log.info("=== gptcache_on ===")
        runner = GPTCacheRunner(dense_retriever, gen_llm, cache=gptcache, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_gptcache, runner, test_examples,
                                          "gptcache_on", out_dir)
        summary["gptcache_on"] = agg
        _print_summary_crag("gptcache_on", agg)

    if "vcache_static" in active:
        log.info("=== vcache_static ===")
        runner = VCacheStaticRunner(dense_retriever, gen_llm,
                                    cache=vcache_static, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_vcache, runner, test_examples,
                                          "vcache_static", out_dir)
        summary["vcache_static"] = agg
        _print_summary_crag("vcache_static", agg)

    if "vcache_verified" in active:
        log.info("=== vcache_verified ===")
        runner = VCacheVerifiedRunner(dense_retriever, gen_llm,
                                      cache=vcache_verified, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_vcache_verified, runner, test_examples,
                                          "vcache_verified", out_dir)
        summary["vcache_verified"] = agg
        _print_summary_crag("vcache_verified", agg)

    if "attrhc_off" in active:
        log.info("=== attrhc_off ===")
        runner = AttrHCOffRunner(
            pipeline=bundle.pipeline, decomposer=attrhc_decomposer, top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(evaluate_attrhc, runner, test_examples,
                                          "attrhc_off", out_dir)
        summary["attrhc_off"] = agg
        _print_summary_crag("attrhc_off", agg)

    if "attrhc_static" in active:
        log.info("=== attrhc_static ===")
        runner = AttrHCStaticRunner(
            dense_retriever, gen_llm,
            cache=attrhc_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            cosine_threshold=args.threshold,
            top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(evaluate_attrhc, runner, test_examples,
                                          "attrhc_static", out_dir)
        summary["attrhc_static"] = agg
        _print_summary_crag("attrhc_static", agg)

    if "attrhc_adaptive" in active:
        log.info("=== attrhc_adaptive ===")
        # Fresh cache + fresh learner (no threshold sharing with attrhc_static)
        adaptive_cache = AttrHC(max_capacity=args.capacity)
        n_inj = _inject_warmup_attrhc(
            adaptive_cache, attrhc_decomposer, bundle.text_enc, warmup_examples,
        )
        log.info("AttrHC-adaptive: %d warmup entries injected", n_inj)
        runner = AttrHCAdaptiveRunner(
            dense_retriever, gen_llm,
            cache=adaptive_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            fallback_threshold=args.threshold,
            top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(evaluate_attrhc, runner, test_examples,
                                          "attrhc_adaptive", out_dir)
        summary["attrhc_adaptive"] = agg
        _print_summary_crag("attrhc_adaptive", agg)

    if "gencache" in active:
        log.info("=== gencache ===")
        runner = GenCacheRunner(dense_retriever, gen_llm, cache=gencache_inst, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_gencache, runner, test_examples,
                                          "gencache", out_dir)
        summary["gencache"] = agg
        _print_summary_crag("gencache", agg)

    # ── Save summary ──────────────────────────────────────────────────────────
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log.info("Summary saved → %s", summary_path)

    # Pretty-print table
    log.info("\n%-28s %6s %6s %6s %8s %8s %8s",
             "config", "F1", "hit", "FP", "para_hit", "hn_hit", "nov_hit")
    log.info("-" * 80)
    for cfg, agg in summary.items():
        bt = agg.get("by_type", {})
        log.info("%-28s %6.3f %6.3f %6.3f %8.3f %8.3f %8.3f",
                 cfg,
                 agg["f1"], agg["cache_hit_rate"], agg["false_positive_rate"],
                 bt.get("paraphrase", {}).get("hit_rate", 0),
                 bt.get("typed_hard_neg", {}).get("hit_rate", 0),
                 bt.get("novel", {}).get("hit_rate", 0))


if __name__ == "__main__":
    main()
