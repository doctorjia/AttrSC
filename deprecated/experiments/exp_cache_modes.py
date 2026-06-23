"""Experiment: Cache-mode ablation.

Base configurations (always run):
  rag_base       — DISABLED, no cache read  (pure RAG baseline)
  strict_enabled — ENABLED, soft_top_k=0   (strict hits as doc pointer)
  soft_enabled   — ENABLED, soft_top_k=3   (strict + soft hits as doc pointer)

Optional configuration (added when --doc-skyline-k > 0):
  doc_skyline    — DISABLED cache, retriever replaced by DocumentSkylineCache
                   (K attribute-diverse representative docs selected from ContentDB)

Cache is pre-populated via direct warmup injection; write-back disabled during
test phase to keep cache states comparable.

Usage:
    python -m experiments.exp_cache_modes \
        --dataset hotpotqa --limit 200 --warmup 50 \
        --backend openai_compat --model gpt-4.1-mini \
        --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY

    # With DocumentSkylineCache:
    python -m experiments.exp_cache_modes \
        --dataset hotpotqa --limit 1500 --warmup 1000 \
        --enrich --doc-skyline-k 2000 \
        --backend openai_compat --model gpt-4.1-mini \
        --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import time
from pathlib import Path

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.metrics import exact_match, f1_score
from attrhc.rag.pipeline import CacheMode
from attrhc.retrieval import DocumentSkylineCache
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from data_pipeline.common import build_loader, take

from experiments.common import (
    build_pipeline,
    direct_inject_warmup,
    seed_db_from_examples,
)

log = logging.getLogger("exp_cache_modes")

# ──────────────────────────────────────────────────────────────────────────────
# Config matrix
# ──────────────────────────────────────────────────────────────────────────────

CONFIGS: list[dict] = [
    dict(name="rag_base",       cache_mode=CacheMode.DISABLED, soft_top_k=0, write_back=False, use_skyline_retrieval=False),
    dict(name="skyline_new",    cache_mode=CacheMode.ENABLED,  soft_top_k=0, write_back=True,  use_skyline_retrieval=True),
    dict(name="strict_enabled", cache_mode=CacheMode.ENABLED,  soft_top_k=0, write_back=False, use_skyline_retrieval=False),
    dict(name="soft_enabled",   cache_mode=CacheMode.ENABLED,  soft_top_k=3, write_back=False, use_skyline_retrieval=False),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cache-mode ablation experiment")
    p.add_argument("--dataset", required=True,
                   choices=["crag", "popqa", "hotpotqa", "timeqa", "loong",
                            "natural_questions", "msmarco", "triviaqa",
                            "pubmed_qa", "quora_qp", "eli5"])
    p.add_argument("--split", default=None)
    p.add_argument("--limit", type=int, default=200,
                   help="Total examples to load (warmup + test)")
    p.add_argument("--warmup", type=int, default=50,
                   help="How many examples to use for cache warmup (direct inject)")
    p.add_argument("--capacity", type=int, default=1000)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="ollama")
    p.add_argument("--model", default="qwen2.5:7b-instruct")
    p.add_argument("--decomp-backend", default=None,
                   help="LLM backend for decomposer (defaults to --backend)")
    p.add_argument("--decomp-model", default=None,
                   help="Model for decomposer (defaults to --model)")
    p.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    p.add_argument("--api-key-env", default="OLLAMA_API_KEY")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--encoder-type", default="local", choices=["local", "openai"])
    p.add_argument("--embedding-model", default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url", default="https://api.openai.com/v1")
    p.add_argument("--data-path", default=None)
    p.add_argument("--out", default="results/exp_cache_modes")
    p.add_argument("--configs", nargs="*", default=None,
                   help="Subset of config names to run (default: all active configs)")
    p.add_argument("--soft-min-score", type=float, default=0.15,
                   help="Minimum soft_lookup score threshold")
    # Cache matching thresholds
    p.add_argument("--theta-tau", type=float, default=0.5,
                   help="Per-type φ_τ threshold (lower = more hits)")
    p.add_argument("--theta-omega", type=float, default=0.7,
                   help="Query similarity ω threshold (lower = more hits)")
    # Ablation flags
    p.add_argument("--no-partial", action="store_true",
                   help="Downgrade PARTIAL cache hits to NONE (no evidence injection)")
    p.add_argument("--store-evidence-ids", action="store_true",
                   help="Store warmup example contexts as evidence_ids (default: disabled)")
    p.add_argument("--offline-warmup", action="store_true",
                   help="Run offline synthetic QA generation to pre-populate cache from enriched docs")
    p.add_argument("--warmup-n-per-doc", type=int, default=3,
                   help="Number of synthetic QA pairs to generate per document (default: 3)")
    p.add_argument("--hit-threshold", type=float, default=0.85,
                   help="Score threshold for three-signal cache hit in skyline_new (default: 0.85)")
    # DocumentSkylineCache options
    p.add_argument("--enrich", action="store_true",
                   help="Enable DocEnricher: add entity/time/numeric/geo attributes to docs")
    p.add_argument("--doc-skyline-k", type=int, default=0,
                   help="Build DocumentSkylineCache with K docs (0=disabled)")
    p.add_argument("--db-cache", default=None,
                   help="Path to persist enriched ContentDB (.pkl); loads existing docs, saves new ones")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ──────────────────────────────────────────────────────────────────────────────

def _cache_hit_state(state: str) -> str:
    """Map pipeline state to cache hit category."""
    if state == "cache_all":
        return "full"
    if state in ("cache_partial", "cache_doc"):
        return "partial"
    return "none"


def evaluate_config(
    cfg: dict,
    test_examples,
    bundle,
    soft_min_score: float,
    doc_skyline: "DocumentSkylineCache | None" = None,
    theta_tau: float = 0.5,
    theta_omega: float = 0.7,
) -> tuple[list[dict], dict]:
    """Run one config on test_examples; return per-query rows + aggregate metrics."""
    pipeline = bundle.pipeline
    pipeline.cache_mode = CacheMode(cfg["cache_mode"])
    pipeline.soft_top_k = cfg["soft_top_k"]
    pipeline.soft_min_score = soft_min_score
    pipeline.write_back = cfg["write_back"]
    pipeline.use_skyline_retrieval = cfg.get("use_skyline_retrieval", True)

    # Optionally swap in the DocumentSkylineCache retriever for this config
    orig_retriever = pipeline.retriever
    if cfg.get("use_doc_skyline") and doc_skyline is not None:
        pipeline.retriever = doc_skyline.make_retriever(
            bundle.text_enc, theta_tau=theta_tau, theta_omega=theta_omega
        )

    rows: list[dict] = []
    hit_counts = {"full": 0, "partial": 0, "none": 0}

    try:
        for ex in test_examples:
            try:
                t0 = time.time()
                result = pipeline.run(ex.question)
                latency_ms = (time.time() - t0) * 1000.0

                gold = ex.answers[0] if ex.answers else ""
                em = exact_match(result.answer, [gold])
                f1 = f1_score(result.answer, [gold])

                hit_cat = _cache_hit_state(result.state)
                hit_counts[hit_cat] += 1

                rows.append({
                    "qid": ex.qid,
                    "query": ex.question,
                    "gold": gold,
                    "answer": result.answer,
                    "state": result.state,
                    "hit": hit_cat,
                    "em": em,
                    "f1": f1,
                    "latency_ms": round(latency_ms, 1),
                    "asr": round(result.asr, 4),
                    "retrieve_ms": round(result.retrieve_time_ms, 1),
                    "generate_ms": round(result.generate_time_ms, 1),
                })
            except Exception as exc:
                log.warning("query %s failed: %s", ex.qid, exc)
                rows.append({"qid": ex.qid, "error": str(exc)})
    finally:
        pipeline.retriever = orig_retriever

    n = len(rows)
    n_valid = sum(1 for r in rows if "error" not in r)
    agg = {
        "n": n,
        "n_valid": n_valid,
        "em": round(sum(r.get("em", 0) for r in rows) / max(n_valid, 1), 4),
        "f1": round(sum(r.get("f1", 0) for r in rows) / max(n_valid, 1), 4),
        "latency_p50_ms": _percentile([r["latency_ms"] for r in rows if "latency_ms" in r], 50),
        "latency_p95_ms": _percentile([r["latency_ms"] for r in rows if "latency_ms" in r], 95),
        "cache_hit_full": round(hit_counts["full"] / max(n_valid, 1), 4),
        "cache_hit_partial": round(hit_counts["partial"] / max(n_valid, 1), 4),
        "cache_hit_none": round(hit_counts["none"] / max(n_valid, 1), 4),
        "asr_mean": round(sum(r.get("asr", 0) for r in rows) / max(n_valid, 1), 4),
    }
    return rows, agg


def _percentile(vals: list[float], p: int) -> float:
    if not vals:
        return 0.0
    vals = sorted(vals)
    idx = max(0, int(len(vals) * p / 100) - 1)
    return round(vals[idx], 1)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out)
    ensure_dir(out_dir)

    # ── Build shared infrastructure ────────────────────────────────────────────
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

    bundle = build_pipeline(
        encoder_cfg=encoder_cfg,
        cache_cfg=cache_cfg,
        llm_cfg=llm_cfg,
        decomp_llm_cfg=decomp_cfg,
        enrich_docs=args.enrich,
    )
    bundle.pipeline.top_k = args.top_k
    bundle.pipeline.no_partial = args.no_partial
    bundle.pipeline.hit_threshold = args.hit_threshold

    # ── Load data ─────────────────────────────────────────────────────────────
    loader = build_loader(args.dataset)
    load_kw: dict = {}
    if args.split:
        load_kw["split"] = args.split
    if args.data_path:
        load_kw["path"] = args.data_path

    all_examples = list(take(loader(**load_kw), args.limit))
    log.info("Loaded %d examples from %s", len(all_examples), args.dataset)

    warmup_examples = all_examples[: args.warmup]
    test_examples = all_examples[args.warmup :]
    log.info("Warmup: %d | Test: %d", len(warmup_examples), len(test_examples))

    # ── Seed ContentDB from all examples (warmup + test) ──────────────────────
    seed_db_from_examples(bundle.db, bundle.text_enc, all_examples,
                          enricher=bundle.enricher,
                          db_cache_path=args.db_cache)
    log.info("ContentDB seeded with %d docs", len(bundle.db.doc_ids()))

    # ── Build DocumentSkylineCache (optional) ─────────────────────────────────
    doc_skyline: DocumentSkylineCache | None = None
    if args.doc_skyline_k > 0:
        if not args.enrich:
            log.warning("--doc-skyline-k set but --enrich not enabled; "
                        "skyline docs will have no typed attribute fields")
        doc_skyline = DocumentSkylineCache.build(bundle.db, k=args.doc_skyline_k)
        stats = doc_skyline.richness_stats()
        log.info("DocumentSkylineCache: %d docs, richness mean=%.1f median=%.1f nonzero=%.1f%%",
                 len(doc_skyline), stats.get("mean_richness", 0),
                 stats.get("median_richness", 0), stats.get("nonzero_frac", 0) * 100)

    # ── Pre-populate cache via direct injection (no LLM cost) ─────────────────
    if warmup_examples:
        injected = direct_inject_warmup(
            bundle.pipeline,
            warmup_examples,
            inject_count=len(warmup_examples),
            confidence=0.85,
            store_evidence_ids=args.store_evidence_ids,
        )
        log.info("Cache pre-populated with %d entries", injected)

    # ── Optional: offline synthetic QA warmup ────────────────────────────────
    if args.offline_warmup:
        from attrhc.offline.synthetic_qa import warmup_cache_from_db
        log.info("Running offline synthetic QA warmup (%d QA/doc)...", args.warmup_n_per_doc)
        syn_inserted = warmup_cache_from_db(
            bundle.db,
            bundle.pipeline.cache,
            bundle.decomposer,
            bundle.text_enc,
            bundle.gen_llm,
            n_questions_per_doc=args.warmup_n_per_doc,
        )
        log.info("Offline warmup: inserted %d synthetic cache entries", syn_inserted)

    # ── Select configs ────────────────────────────────────────────────────────
    all_configs = list(CONFIGS)
    if doc_skyline is not None:
        all_configs.append(
            dict(name="doc_skyline", cache_mode=CacheMode.DISABLED,
                 soft_top_k=0, write_back=False, use_doc_skyline=True)
        )

    active_configs = all_configs
    if args.configs:
        names = set(args.configs)
        active_configs = [c for c in all_configs if c["name"] in names]
        if not active_configs:
            log.error("No matching configs in --configs %s", args.configs)
            return

    # ── Run each config ───────────────────────────────────────────────────────
    summary: dict[str, dict] = {}

    for cfg in active_configs:
        name = cfg["name"]
        log.info("=== Running config: %s ===", name)

        rows, agg = evaluate_config(
            cfg, test_examples, bundle, args.soft_min_score,
            doc_skyline=doc_skyline,
            theta_tau=args.theta_tau,
            theta_omega=args.theta_omega,
        )

        write_jsonl(out_dir / f"{name}_per_query.jsonl", rows)
        summary[name] = agg
        log.info(
            "%s → EM=%.3f F1=%.3f hit_full=%.2f hit_partial=%.2f lat_p50=%.0fms",
            name,
            agg["em"], agg["f1"],
            agg["cache_hit_full"], agg["cache_hit_partial"],
            agg["latency_p50_ms"],
        )

    # ── Write summary ─────────────────────────────────────────────────────────
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("Summary written to %s", summary_path)

    # ── Print comparison table ────────────────────────────────────────────────
    header = f"{'Config':<22} {'EM':>6} {'F1':>6} {'Hit-Full':>9} {'Hit-Part':>9} {'Hit-None':>9} {'P50ms':>7} {'P95ms':>7}"
    print("\n" + header)
    print("-" * len(header))
    for name, agg in summary.items():
        print(
            f"{name:<22} {agg['em']:>6.3f} {agg['f1']:>6.3f} "
            f"{agg['cache_hit_full']:>9.3f} {agg['cache_hit_partial']:>9.3f} "
            f"{agg['cache_hit_none']:>9.3f} {agg['latency_p50_ms']:>7.0f} {agg['latency_p95_ms']:>7.0f}"
        )
    print()


if __name__ == "__main__":
    main()
