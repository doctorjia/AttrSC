"""Experiment: Cache-Craft vs plain-RAG latency/quality ablation.

Compares four configurations that differ in whether vLLM prefix-caching
is enabled and whether chunks are reordered canonically:

  rag_vllm_base    — vLLM, no prefix-caching, natural retrieval order
  rag_vllm_prefix  — vLLM, prefix-caching ON, natural retrieval order
  cachecraft_cold  — vLLM, prefix-caching ON, canonical chunk order (no warmup)
  cachecraft_warm  — vLLM, prefix-caching ON, canonical chunk order + warmup

Each config shares the same dense retriever and ContentDB so retrieval
quality is identical; only KV-cache utilisation and generation latency differ.

The pipeline is backed by a local vLLM server started/stopped per run.
Warmup examples are used to seed the ContentDB; the held-out test set is
evaluated for EM, F1, latency percentiles, and prefix-cache hit rate.

Usage::

    python -m experiments.exp_cachecraft \\
        --dataset hotpotqa --limit 200 --warmup 50 \\
        --model NousResearch/Meta-Llama-3-8B-Instruct \\
        --port 8000

Requires vLLM to be installed and at least one GPU (or set
--gpu-memory-utilization 0 for CPU-only tiny models during testing).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from attrhc.encoders.text_encoder import TextEncoder, OpenAIEmbedding
from attrhc.config import EncoderConfig
from attrhc.metrics import exact_match, f1_score
from attrhc.retrieval import ContentDB, DenseRetriever
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from baselines.cachecraft.chunk_cache import ChunkCache
from baselines.cachecraft.llm_backend import VLLMBackend
from baselines.cachecraft.pipeline import CacheCraftRAGPipeline, CacheCraftResult
from baselines.cachecraft.vllm_server import VLLMServer

from data_pipeline.common import build_loader, take
from experiments.common import seed_db_from_examples

log = logging.getLogger("exp_cachecraft")


# ──────────────────────────────────────────────────────────────────────────────
# Config matrix
# ──────────────────────────────────────────────────────────────────────────────

CONFIGS = [
    dict(name="rag_vllm_base",   enable_prefix_caching=False, canonical_order=False, do_warmup=False, force_restart=False),
    dict(name="rag_vllm_prefix", enable_prefix_caching=True,  canonical_order=False, do_warmup=False, force_restart=False),
    # force_restart=True ensures cachecraft_cold sees a fresh KV cache,
    # not the residual blocks built during rag_vllm_prefix.
    dict(name="cachecraft_cold", enable_prefix_caching=True,  canonical_order=True,  do_warmup=False, force_restart=True),
    dict(name="cachecraft_warm", enable_prefix_caching=True,  canonical_order=True,  do_warmup=True,  force_restart=True),
]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _percentile(vals: list[float], p: int) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = max(0, int(len(s) * p / 100) - 1)
    return round(s[idx], 1)


def evaluate_config(
    cfg: dict,
    test_examples,
    pipeline: CacheCraftRAGPipeline,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for ex in test_examples:
        try:
            t0 = time.time()
            result: CacheCraftResult = pipeline.run(ex.question)
            latency_ms = (time.time() - t0) * 1000.0

            gold = ex.answers[0] if ex.answers else ""
            em = exact_match(result.answer, [gold])
            f1 = f1_score(result.answer, [gold])

            rows.append({
                "qid": ex.qid,
                "query": ex.question,
                "gold": gold,
                "answer": result.answer,
                "state": result.state,
                "em": em,
                "f1": f1,
                "latency_ms": round(latency_ms, 1),
                "retrieve_ms": result.retrieve_ms,
                "generate_ms": result.generate_ms,
                "prefix_hit_rate": result.prefix_hit_rate,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
            })
        except Exception as exc:
            log.warning("query %s failed: %s", ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})

    n = len(rows)
    n_valid = sum(1 for r in rows if "error" not in r)
    agg = {
        "n": n,
        "n_valid": n_valid,
        "em": round(sum(r.get("em", 0) for r in rows) / max(n_valid, 1), 4),
        "f1": round(sum(r.get("f1", 0) for r in rows) / max(n_valid, 1), 4),
        "latency_p50_ms": _percentile([r["latency_ms"] for r in rows if "latency_ms" in r], 50),
        "latency_p95_ms": _percentile([r["latency_ms"] for r in rows if "latency_ms" in r], 95),
        "generate_p50_ms": _percentile([r["generate_ms"] for r in rows if "generate_ms" in r], 50),
        "generate_p95_ms": _percentile([r["generate_ms"] for r in rows if "generate_ms" in r], 95),
        "prefix_hit_rate_mean": round(
            sum(r.get("prefix_hit_rate", 0) for r in rows) / max(n_valid, 1), 4
        ),
        "prompt_tokens_mean": round(
            sum(r.get("prompt_tokens", 0) for r in rows) / max(n_valid, 1), 1
        ),
    }
    return rows, agg


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cache-Craft ablation experiment")
    p.add_argument("--dataset", required=True,
                   choices=["crag", "popqa", "hotpotqa", "timeqa", "loong",
                            "natural_questions", "msmarco", "triviaqa",
                            "pubmed_qa", "quora_qp", "eli5"])
    p.add_argument("--split", default=None)
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--warmup", type=int, default=50,
                   help="Examples used to seed ContentDB (not evaluated)")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    # vLLM server args
    p.add_argument("--model", default="NousResearch/Meta-Llama-3-8B-Instruct",
                   help="vLLM model ID or local HuggingFace path")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--vllm-startup-timeout", type=float, default=300.0,
                   help="Seconds to wait for vLLM /health before aborting")
    p.add_argument("--vllm-log", default=None,
                   help="Redirect vLLM stdout/stderr to this file")
    # Encoder args
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--encoder-type", default="local", choices=["local", "openai"])
    p.add_argument("--embedding-model", default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url", default="https://api.openai.com/v1")
    # Misc
    p.add_argument("--data-path", default=None)
    p.add_argument("--out", default="results/exp_cachecraft")
    p.add_argument("--configs", nargs="*", default=None,
                   help="Subset of config names to run (default: all 4)")
    p.add_argument("--chunk-warmup-batch", type=int, default=8,
                   help="Batch size for chunk warmup requests")
    return p.parse_args()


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

    # ── Build encoder + retriever ─────────────────────────────────────────────
    encoder_cfg = EncoderConfig(
        text_model=args.text_model,
        encoder_type=args.encoder_type,
        embedding_model=args.embedding_model,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
    )
    if encoder_cfg.encoder_type == "openai":
        text_enc = OpenAIEmbedding(
            model=encoder_cfg.embedding_model,
            api_key=encoder_cfg.embedding_api_key_env,
            base_url=encoder_cfg.embedding_base_url,
        )
        actual_dim = int(text_enc.dim)
    else:
        text_enc = TextEncoder(
            model_name=encoder_cfg.text_model,
            device=encoder_cfg.device,
            batch_size=encoder_cfg.batch_size,
            max_length=encoder_cfg.max_length,
            normalize=encoder_cfg.normalize,
        )
        actual_dim = encoder_cfg.text_dim

    db = ContentDB(dim=actual_dim)
    retriever = DenseRetriever(db=db, encoder=text_enc)
    chunk_cache = ChunkCache()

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
    log.info("Warmup (ContentDB seed): %d | Test: %d", len(warmup_examples), len(test_examples))

    # ── Seed ContentDB ────────────────────────────────────────────────────────
    seed_db_from_examples(db, text_enc, all_examples)
    log.info("ContentDB seeded with %d docs", len(db.doc_ids()))

    # ── Select configs ────────────────────────────────────────────────────────
    active_configs = CONFIGS
    if args.configs:
        names = set(args.configs)
        active_configs = [c for c in CONFIGS if c["name"] in names]
        if not active_configs:
            log.error("No matching configs in --configs %s", args.configs)
            return

    # Group by prefix-caching flag to minimise server restarts
    server = VLLMServer()
    summary: dict[str, dict] = {}

    current_prefix_enabled: bool | None = None

    try:
        for cfg in active_configs:
            name = cfg["name"]
            needs_prefix = cfg["enable_prefix_caching"]

            # ── Start / restart vLLM when needed ─────────────────────────────
            needs_restart = (
                current_prefix_enabled != needs_prefix   # flag changed
                or cfg.get("force_restart", False)        # explicit KV-cache flush
            )
            if needs_restart:
                if server.is_running():
                    log.info(
                        "Restarting vLLM for config %s (prefix_caching: %s → %s, force=%s)",
                        name, current_prefix_enabled, needs_prefix, cfg.get("force_restart"),
                    )
                    server.stop()
                    time.sleep(5)

                vllm_log = str(out_dir / f"vllm_{name}.log") if args.vllm_log is None else args.vllm_log
                server.start(
                    model=args.model,
                    port=args.port,
                    tensor_parallel_size=args.tensor_parallel_size,
                    gpu_memory_utilization=args.gpu_memory_utilization,
                    max_model_len=args.max_model_len,
                    enable_prefix_caching=needs_prefix,
                    log_file=vllm_log,
                )
                if not server.wait_healthy(timeout=args.vllm_startup_timeout):
                    log.error("vLLM startup failed for config %s — skipping", name)
                    continue
                current_prefix_enabled = needs_prefix

            backend = VLLMBackend(
                base_url=server.base_url(),
                model=args.model,
            )

            # ── Optional chunk warmup ─────────────────────────────────────────
            if cfg["do_warmup"]:
                all_docs = list(db._docs.values())
                log.info("=== Warming up %d chunks for %s ===", len(all_docs), name)
                chunk_cache.warmup(all_docs, backend, batch_size=args.chunk_warmup_batch)

            # ── Build pipeline for this config ────────────────────────────────
            pipeline = CacheCraftRAGPipeline(
                retriever=retriever,
                llm=backend,
                chunk_cache=chunk_cache,
                top_k=args.top_k,
                use_canonical_order=cfg["canonical_order"],
                state_label=name,
            )

            log.info("=== Running config: %s ===", name)
            rows, agg = evaluate_config(cfg, test_examples, pipeline)

            write_jsonl(out_dir / f"{name}_per_query.jsonl", rows)
            summary[name] = agg
            log.info(
                "%s → EM=%.3f F1=%.3f lat_p50=%.0fms gen_p50=%.0fms prefix_hit=%.3f",
                name, agg["em"], agg["f1"],
                agg["latency_p50_ms"], agg["generate_p50_ms"],
                agg["prefix_hit_rate_mean"],
            )

    finally:
        server.stop()

    # ── Write summary ─────────────────────────────────────────────────────────
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("Summary written to %s", summary_path)

    # ── Print comparison table ────────────────────────────────────────────────
    hdr = (f"{'Config':<22} {'EM':>6} {'F1':>6} "
           f"{'Lat-P50':>8} {'Lat-P95':>8} "
           f"{'Gen-P50':>8} {'Gen-P95':>8} "
           f"{'PrefixHit':>10}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for name, agg in summary.items():
        print(
            f"{name:<22} {agg['em']:>6.3f} {agg['f1']:>6.3f} "
            f"{agg['latency_p50_ms']:>8.0f} {agg['latency_p95_ms']:>8.0f} "
            f"{agg['generate_p50_ms']:>8.0f} {agg['generate_p95_ms']:>8.0f} "
            f"{agg['prefix_hit_rate_mean']:>10.3f}"
        )
    print()


if __name__ == "__main__":
    main()
