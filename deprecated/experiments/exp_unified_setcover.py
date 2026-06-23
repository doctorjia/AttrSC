"""Experiment: Unified set-cover retrieval ablation on PopQA.

Three configurations over a Wikipedia passage corpus:

  rag_base        — DISABLED cache, pure skyline retrieval (baseline)
  strict_setcover — ENABLED,  theta_tau=0.5, theta_omega=0.7
  soft_setcover   — ENABLED,  theta_tau=0.3, theta_omega=0.5

Cache is pre-populated via direct_inject_warmup_with_retrieval (retrieves
corpus passages as evidence_ids — required because PopQA has no bundled contexts).

Usage:
    # 1. Build corpus first (one-time):
    python -m experiments.build_popqa_corpus \\
        --out data/popqa_wiki_corpus/passages.jsonl

    # 2. Run experiment:
    python -m experiments.exp_unified_setcover \\
        --corpus data/popqa_wiki_corpus/passages.jsonl \\
        --limit 500 --warmup 150 \\
        --backend openai_compat --model gpt-4.1-mini \\
        --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --out results/exp_unified_setcover_popqa
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path

import numpy as np

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.metrics import exact_match, f1_score
from attrhc.rag.pipeline import CacheMode

# NOTE: load_popqa removed — this experiment is archived (PopQA loader removed)
from experiments.common import (
    PipelineBundle,
    build_pipeline,
    direct_inject_warmup_with_retrieval,
)

log = logging.getLogger("exp_unified_setcover")

# ── Config matrix ─────────────────────────────────────────────────────────────

CONFIGS: list[dict] = [
    dict(name="rag_base",        cache_mode=CacheMode.DISABLED, theta_tau=0.5, theta_omega=0.7),
    dict(name="strict_setcover", cache_mode=CacheMode.ENABLED,  theta_tau=0.5, theta_omega=0.7),
    dict(name="soft_setcover",   cache_mode=CacheMode.ENABLED,  theta_tau=0.3, theta_omega=0.5),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified set-cover ablation on PopQA")
    p.add_argument("--corpus", required=True,
                   help="Path to passages.jsonl built by build_popqa_corpus.py")
    p.add_argument("--limit", type=int, default=500,
                   help="Total PopQA examples to load (warmup + test)")
    p.add_argument("--warmup", type=int, default=150,
                   help="Examples to use for cache warmup")
    p.add_argument("--capacity", type=int, default=2000)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="ollama")
    p.add_argument("--model", default="qwen2.5:7b-instruct")
    p.add_argument("--decomp-backend", default=None)
    p.add_argument("--decomp-model", default=None)
    p.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    p.add_argument("--api-key-env", default="OLLAMA_API_KEY")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--encoder-type", default="local", choices=["local", "openai"])
    p.add_argument("--embedding-model", default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url", default="https://api.openai.com/v1")
    p.add_argument("--theta-tau", type=float, default=None,
                   help="Override theta_tau for all ENABLED configs")
    p.add_argument("--theta-omega", type=float, default=None,
                   help="Override theta_omega for all ENABLED configs")
    p.add_argument("--out", default="results/exp_unified_setcover_popqa")
    p.add_argument("--configs", nargs="*", default=None,
                   help="Subset of config names to run (default: all 3)")
    return p.parse_args()


# ── Corpus loading ─────────────────────────────────────────────────────────────

def seed_db_from_corpus_jsonl(db, text_enc, corpus_path: str, enricher=None, batch_size: int = 256) -> int:
    """Load passages.jsonl into ContentDB with optional DocEnricher."""
    from attrhc.retrieval.content_db import Document

    pending_ids: list[str] = []
    pending_texts: list[str] = []
    total = 0

    def _flush():
        nonlocal total
        embs = text_enc.encode(pending_texts)
        if enricher is not None:
            docs = [
                Document(doc_id=did, text=txt, embedding=np.asarray(emb, dtype=np.float32))
                for did, txt, emb in zip(pending_ids, pending_texts, embs)
            ]
            enricher.enrich_batch(docs)
            for doc in docs:
                db.add_attributed(doc)
        else:
            for did, txt, emb in zip(pending_ids, pending_texts, embs):
                db.add(did, txt, emb)
        total += len(pending_ids)

    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            doc_id = record["doc_id"]
            if db.get(doc_id) is not None:
                continue
            pending_ids.append(doc_id)
            pending_texts.append(record["text"])
            if len(pending_ids) >= batch_size:
                _flush()
                pending_ids.clear()
                pending_texts.clear()
    if pending_ids:
        _flush()

    return total


# ── Evaluation ─────────────────────────────────────────────────────────────────

def _cache_hit_state(state: str) -> str:
    if state == "cache_all":
        return "full"
    if state == "cache_partial":
        return "partial"
    return "none"


def _percentile(vals: list[float], p: int) -> float:
    if not vals:
        return 0.0
    vs = sorted(vals)
    idx = max(0, int(len(vs) * p / 100) - 1)
    return round(vs[idx], 1)


def evaluate_config(cfg: dict, test_examples: list, bundle: PipelineBundle) -> tuple[list[dict], dict]:
    """Run one config on test_examples; return per-query rows + aggregate metrics."""
    pipeline = bundle.pipeline
    orig_cache_mode = pipeline.cache_mode
    orig_theta_tau = pipeline.cache._theta_tau
    orig_theta_omega = pipeline.cache._theta_omega
    orig_write_back = pipeline.write_back
    try:
        pipeline.cache_mode = CacheMode(cfg["cache_mode"])
        pipeline.cache._theta_tau = cfg["theta_tau"]
        pipeline.cache._theta_omega = cfg["theta_omega"]
        pipeline.write_back = False

        rows: list[dict] = []
        hit_counts = {"full": 0, "partial": 0, "none": 0}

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
                    "qid": getattr(ex, "qid", ""),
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
                log.warning("query %s failed: %s", getattr(ex, "qid", "?"), exc)
                rows.append({"qid": getattr(ex, "qid", "?"), "error": str(exc)})

        n_valid = sum(1 for r in rows if "error" not in r)
        agg = {
            "n": len(rows),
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
    finally:
        pipeline.cache_mode = orig_cache_mode
        pipeline.cache._theta_tau = orig_theta_tau
        pipeline.cache._theta_omega = orig_theta_omega
        pipeline.write_back = orig_write_back


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Build infrastructure ──────────────────────────────────────────────────
    encoder_cfg = EncoderConfig(
        text_model=args.text_model,
        encoder_type=args.encoder_type,
        embedding_model=args.embedding_model,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
    )
    cache_cfg = CacheConfig(
        max_capacity=args.capacity,
        theta_tau=args.theta_tau if args.theta_tau is not None else 0.5,
        theta_omega=args.theta_omega if args.theta_omega is not None else 0.7,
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
        enrich_docs=True,
    )
    bundle.pipeline.top_k = args.top_k

    # ── Load corpus into ContentDB ────────────────────────────────────────────
    log.info("Loading corpus from %s ...", args.corpus)
    n_docs = seed_db_from_corpus_jsonl(
        bundle.db, bundle.text_enc, args.corpus, enricher=bundle.enricher
    )
    log.info("ContentDB seeded with %d passages", n_docs)

    # ── Load PopQA examples ───────────────────────────────────────────────────
    all_examples = list(load_popqa(split="test", limit=args.limit))
    log.info("Loaded %d PopQA examples", len(all_examples))

    warmup_examples = all_examples[: args.warmup]
    test_examples = all_examples[args.warmup :]
    log.info("Warmup: %d | Test: %d", len(warmup_examples), len(test_examples))

    # ── Warmup ────────────────────────────────────────────────────────────────
    if warmup_examples:
        injected = direct_inject_warmup_with_retrieval(
            bundle.pipeline,
            warmup_examples,
            inject_count=len(warmup_examples),
            confidence=0.85,
            retrieve_k=5,
        )
        log.info("Cache pre-populated with %d entries", injected)

    # ── Apply per-config theta overrides ─────────────────────────────────────
    active_configs = [c.copy() for c in CONFIGS]
    if args.configs:
        names = set(args.configs)
        active_configs = [c for c in active_configs if c["name"] in names]
    if args.theta_tau is not None or args.theta_omega is not None:
        for cfg in active_configs:
            if cfg["cache_mode"] == CacheMode.ENABLED:
                if args.theta_tau is not None:
                    cfg["theta_tau"] = args.theta_tau
                if args.theta_omega is not None:
                    cfg["theta_omega"] = args.theta_omega

    # ── Run each config ───────────────────────────────────────────────────────
    summary: dict[str, dict] = {}
    for cfg in active_configs:
        name = cfg["name"]
        log.info("=== Running config: %s ===", name)
        rows, agg = evaluate_config(cfg, test_examples, bundle)
        per_query_path = out_dir / f"{name}_per_query.jsonl"
        with per_query_path.open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        summary[name] = agg
        log.info(
            "%s → EM=%.3f F1=%.3f hit_full=%.3f hit_partial=%.3f lat_p50=%.0fms",
            name, agg["em"], agg["f1"],
            agg["cache_hit_full"], agg["cache_hit_partial"],
            agg["latency_p50_ms"],
        )

    # ── Write summary ─────────────────────────────────────────────────────────
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("Summary written to %s", summary_path)

    header = (
        f"{'Config':<20} {'EM':>6} {'F1':>6} {'Hit-Full':>9} "
        f"{'Hit-Part':>9} {'Hit-None':>9} {'P50ms':>7} {'P95ms':>7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for name, agg in summary.items():
        print(
            f"{name:<20} {agg['em']:>6.3f} {agg['f1']:>6.3f} "
            f"{agg['cache_hit_full']:>9.3f} {agg['cache_hit_partial']:>9.3f} "
            f"{agg['cache_hit_none']:>9.3f} {agg['latency_p50_ms']:>7.0f} "
            f"{agg['latency_p95_ms']:>7.0f}"
        )
    print()


if __name__ == "__main__":
    main()
