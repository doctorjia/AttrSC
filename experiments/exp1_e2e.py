"""Experiment 1: End-to-end QA evaluation (PDF slide 23).

For each dataset in {CRAG, PopQA, HotpotQA, TimeQA, Loong}:
- Build AttrHC pipeline.
- Stream queries; record EM/F1, ASR/HCVR, Recall@k, P50/P95 latency.
- Compare AttrHC pipeline against:
    * RAG-only (cache disabled — by setting capacity=0 it always misses)
    * AttrHC (write_back=True, full pipeline)

Usage:
    python -m experiments.exp1_e2e --dataset hotpotqa --limit 200 \
        --backend openai_compat --model gpt-4o-mini --base-url https://api.deepseek.com/v1
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.metrics import LatencyTracker, exact_match, f1_score
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from data_pipeline.common import build_loader, take

from experiments.common import build_pipeline, direct_inject_warmup, seed_db_from_examples, warmup_cache

log = logging.getLogger("exp1")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["crag", "popqa", "hotpotqa", "timeqa", "loong", "natural_questions", "msmarco", "triviaqa", "pubmed_qa", "quora_qp", "eli5"])
    p.add_argument("--split", default=None)
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--cache", choices=["on", "off"], default="on")
    p.add_argument("--capacity", type=int, default=1000)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="ollama")
    p.add_argument("--model", default="qwen2.5:7b-instruct")
    p.add_argument("--decomp-backend", default="ollama")
    p.add_argument("--decomp-model", default="qwen2.5:1.5b-instruct")
    p.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    p.add_argument("--api-key-env", default="OLLAMA_API_KEY")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--out", default="results/exp1")
    p.add_argument("--warmup", type=int, default=50, help="number of warmup queries before timed run")
    p.add_argument(
        "--warmup-strategy",
        choices=["pipeline", "direct_gold", "none"],
        default="pipeline",
        help=(
            "pipeline: run queries through full pipeline in warmup_mode (current default); "
            "direct_gold: inject gold answers directly into cache, bypassing LLM generation "
            "(fast, but unfair accuracy comparison when --warmup-split=0); "
            "none: no warmup, track cold-start evolution via --window-size"
        ),
    )
    p.add_argument(
        "--warmup-split",
        type=float,
        default=0.0,
        help=(
            "Fraction [0,1) of examples to use exclusively for warmup (held out from evaluation). "
            "0.0 means use same examples for warmup and test (see fairness caveat in docs). "
            "E.g. 0.3 means first 30%% for warmup, last 70%% for evaluation."
        ),
    )
    p.add_argument(
        "--window-size",
        type=int,
        default=50,
        help="Rolling window size for per-window metric snapshots (0 = disable)",
    )
    p.add_argument("--data-path", default=None, help="local jsonl path (CRAG)")
    p.add_argument("--encoder-type", default="local", choices=["local", "openai"])
    p.add_argument("--embedding-model", default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url", default="https://api.openai.com/v1")
    p.add_argument("--enrich-docs", action="store_true", default=False,
                   help="Enable DocEnricher for typed attribute extraction (entity/time/numeric/geo)")
    p.add_argument("--sim-threshold", type=float, default=0.8,
                   help="Cache sub-goal matching similarity threshold (higher = more precise, fewer hits)")
    p.add_argument("--min-serve-confidence", type=float, default=0.0,
                   help="Only serve cache entries with confidence >= this value")
    p.add_argument("--write-back-threshold", type=float, default=0.7,
                   help="Minimum overall score required to write an answer back to cache")
    p.add_argument("--skyline-mode", default="pareto", choices=["pareto", "linear", "v2"],
                   help="Skyline eviction strategy: pareto (4-dim HV), linear (task_phi), v2 (typed skyline + batch merge)")
    p.add_argument(
        "--batch-size", type=int, default=1,
        help="Number of queries per batch for v2 skyline lookup (only used with --skyline-mode v2)"
    )
    # ── verification ablation flags ───────────────────────────────────────────
    p.add_argument(
        "--semantic-only", action="store_true", default=False,
        help="[Ablation] Collapse all typed sub-goals to SemanticSubGoal before cache lookup. "
             "Measures marginal value of typed dimensions (TIME/NUMERIC/GEO/ENTITY) vs pure semantic."
    )
    p.add_argument(
        "--no-partial", action="store_true", default=False,
        help="[Ablation] Downgrade PARTIAL cache hits to NONE (full retrieval+generation). "
             "Measures whether PARTIAL-state fragment injection is the primary F1 drag."
    )
    p.add_argument(
        "--log-subgoal-types", action="store_true", default=False,
        help="Log per-query sub-goal type breakdown in per_query.jsonl for post-hoc hit-quality analysis."
    )
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args()
    set_seed(args.seed)

    encoder_cfg = EncoderConfig(
        text_model=args.text_model,
        encoder_type=args.encoder_type,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
        embedding_model=args.embedding_model,
    )
    capacity = 0 if args.cache == "off" else args.capacity
    cache_cfg = CacheConfig(
        max_capacity=capacity,
        skyline_mode=args.skyline_mode,
        lookup_batch_size=args.batch_size,
        similarity_threshold=args.sim_threshold,
        min_serve_confidence=args.min_serve_confidence,
    )
    llm_cfg = LLMConfig(
        backend=args.backend,
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )
    decomp_llm_cfg = LLMConfig(
        backend=args.decomp_backend,
        model_id=args.decomp_model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )
    bundle = build_pipeline(encoder_cfg, cache_cfg, llm_cfg, decomp_llm_cfg, enrich_docs=args.enrich_docs)
    bundle.pipeline.top_k = args.top_k
    bundle.pipeline.write_back_threshold = args.write_back_threshold
    bundle.pipeline.semantic_only = getattr(args, "semantic_only", False)
    bundle.pipeline.no_partial = getattr(args, "no_partial", False)

    loader = build_loader(args.dataset)
    kw: dict = {}
    if args.split:
        kw["split"] = args.split
    if args.data_path:
        kw["path"] = args.data_path
    all_examples = take(loader(limit=args.limit, **kw), args.limit)

    # Split warmup corpus from evaluation corpus when requested.
    warmup_split = max(0.0, min(0.99, args.warmup_split))
    if warmup_split > 0.0:
        n_warmup_corpus = int(len(all_examples) * warmup_split)
        warmup_corpus = all_examples[:n_warmup_corpus]
        examples = all_examples[n_warmup_corpus:]
        log.info(
            "warmup-split %.0f%%: %d warmup examples, %d test examples",
            warmup_split * 100,
            len(warmup_corpus),
            len(examples),
        )
    else:
        warmup_corpus = all_examples
        examples = all_examples

    log.info("seeding ContentDB with %d examples%s...", len(all_examples), " (with enrichment)" if bundle.enricher else "")
    t_enrich0 = time.time()
    seed_db_from_examples(bundle.db, bundle.text_enc, all_examples, enricher=bundle.enricher)
    enrich_time_ms = (time.time() - t_enrich0) * 1000.0
    log.info("ContentDB ready in %.0fms (enrich=%s)", enrich_time_ms, bundle.enricher is not None)

    warmup_strategy = args.warmup_strategy if args.cache == "on" else "none"
    if warmup_strategy == "pipeline" and args.warmup > 0:
        log.info("warmup[pipeline]: running %d queries through pipeline...", args.warmup)
        warmup_cache(bundle.pipeline, warmup_corpus, warmup_queries=args.warmup)
    elif warmup_strategy == "direct_gold":
        inject_n = args.warmup if args.warmup > 0 else len(warmup_corpus)
        log.info(
            "warmup[direct_gold]: injecting %d gold answers into cache "
            "(NOTE: unfair accuracy comparison when warmup-split=0)",
            inject_n,
        )
        direct_inject_warmup(bundle.pipeline, warmup_corpus, inject_count=inject_n)
    elif warmup_strategy == "none":
        log.info("warmup[none]: cold start — tracking metric evolution via window-size=%d", args.window_size)

    lat = LatencyTracker()
    decomp_lat = LatencyTracker()
    lookup_lat = LatencyTracker()
    retrieve_lat = LatencyTracker()
    generate_lat = LatencyTracker()
    em_sum = f1_sum = asr_sum = hcvr_sum = 0.0
    rows: list[dict] = []
    cache_states = {"cache_all": 0, "cache_partial": 0, "cache_none": 0}
    window_snapshots: list[dict] = []
    window_size = args.window_size if args.window_size > 0 else 0

    for idx, ex in enumerate(examples):
        t0 = time.time()
        result = bundle.pipeline.run(ex.question)
        total_lat = (time.time() - t0) * 1000.0
        lat.record(total_lat)
        decomp_lat.record(result.decomp_time_ms)
        lookup_lat.record(result.lookup_time_ms)
        retrieve_lat.record(result.retrieve_time_ms)
        generate_lat.record(result.generate_time_ms)
        em = exact_match(result.answer, ex.answers)
        f1 = f1_score(result.answer, ex.answers)
        em_sum += em
        f1_sum += f1
        asr_sum += result.asr
        hcvr_sum += result.hcvr
        cache_states[result.state] = cache_states.get(result.state, 0) + 1
        row: dict = {
            "idx": idx,
            "qid": ex.qid,
            "question": ex.question,
            "answer": result.answer,
            "gold": ex.answers,
            "em": em,
            "f1": f1,
            "asr": result.asr,
            "hcvr": result.hcvr,
            "state": result.state,
            "latency_ms": result.latency_ms,
            "decomp_time_ms": result.decomp_time_ms,
            "lookup_time_ms": result.lookup_time_ms,
            "retrieve_time_ms": result.retrieve_time_ms,
            "generate_time_ms": result.generate_time_ms,
            "cache_size": len(bundle.cache.entries),
        }
        if getattr(args, "log_subgoal_types", False):
            row["subgoal_types"] = result.debug.get("subgoal_types", [])
        rows.append(row)

        # Emit a rolling-window snapshot at the end of each window.
        if window_size > 0 and (idx + 1) % window_size == 0:
            w_rows = rows[idx + 1 - window_size: idx + 1]
            w_n = len(w_rows)
            w_states = {"cache_all": 0, "cache_partial": 0, "cache_none": 0}
            for r in w_rows:
                w_states[r["state"]] = w_states.get(r["state"], 0) + 1
            window_snapshots.append({
                "window_end_idx": idx + 1,
                "window_size": w_n,
                "em": sum(r["em"] for r in w_rows) / w_n,
                "f1": sum(r["f1"] for r in w_rows) / w_n,
                "asr": sum(r["asr"] for r in w_rows) / w_n,
                "latency_p50": sorted(r["latency_ms"] for r in w_rows)[w_n // 2],
                "latency_p95": sorted(r["latency_ms"] for r in w_rows)[int(w_n * 0.95)],
                "cache_all_rate": w_states["cache_all"] / w_n,
                "cache_partial_rate": w_states["cache_partial"] / w_n,
                "cache_none_rate": w_states["cache_none"] / w_n,
                "cache_hit_rate": (w_states["cache_all"] + w_states["cache_partial"]) / w_n,
                "cache_size": rows[idx]["cache_size"],
                "state_counts": w_states,
            })
            log.info(
                "window [%d-%d]: em=%.3f f1=%.3f hit_rate=%.3f cache_all=%.3f p50_ms=%.0f cache_sz=%d",
                idx + 1 - window_size,
                idx,
                window_snapshots[-1]["em"],
                window_snapshots[-1]["f1"],
                window_snapshots[-1]["cache_hit_rate"],
                window_snapshots[-1]["cache_all_rate"],
                window_snapshots[-1]["latency_p50"],
                window_snapshots[-1]["cache_size"],
            )

    n = max(1, len(examples))

    # ── token & cost accounting ────────────────────────────────────────────────
    ts = bundle.pipeline._token_stats
    emb_tokens = getattr(bundle.text_enc, "_total_tokens", 0)
    # gpt-4o-mini pricing (per 1M tokens): input $0.15, output $0.60
    # text-embedding-3-small pricing: $0.02 / 1M tokens
    _GPT_IN  = 0.15 / 1_000_000
    _GPT_OUT = 0.60 / 1_000_000
    _EMB     = 0.02 / 1_000_000
    total_input  = ts["decomp_prompt"]  + ts["gen_prompt"]  + ts["eval_prompt"]
    total_output = ts["decomp_completion"] + ts["gen_completion"] + ts["eval_completion"]
    cost_usd = (total_input * _GPT_IN + total_output * _GPT_OUT + emb_tokens * _EMB)

    token_stats = {
        "decomp_prompt":      ts["decomp_prompt"],
        "decomp_completion":  ts["decomp_completion"],
        "gen_prompt":         ts["gen_prompt"],
        "gen_completion":     ts["gen_completion"],
        "eval_prompt":        ts["eval_prompt"],
        "eval_completion":    ts["eval_completion"],
        "total_input":        total_input,
        "total_output":       total_output,
        "embedding_tokens":   emb_tokens,
        "cost_usd":           round(cost_usd, 4),
        "cost_per_query_usd": round(cost_usd / n, 6),
    }

    summary = {
        "dataset": args.dataset,
        "n": n,
        "warmup_strategy": warmup_strategy,
        "warmup_split": warmup_split,
        "em": em_sum / n,
        "f1": f1_sum / n,
        "asr": asr_sum / n,
        "hcvr": hcvr_sum / n,
        "cache_state_counts": cache_states,
        "cache_hit_rate": (cache_states.get("cache_all", 0) + cache_states.get("cache_partial", 0)) / n,
        "final_cache_size": len(bundle.cache.entries),
        "enrich_time_ms": enrich_time_ms,
        "token_stats": token_stats,
        "latency": lat.quantiles(),
        "timing_breakdown": {
            "decomp": decomp_lat.quantiles(),
            "lookup": lookup_lat.quantiles(),
            "retrieve": retrieve_lat.quantiles(),
            "generate": generate_lat.quantiles(),
        },
        "config": vars(args),
    }
    out_dir = ensure_dir(Path(args.out) / args.dataset)
    tag = f"{args.cache}_{warmup_strategy}"
    write_jsonl(out_dir / f"per_query_{tag}.jsonl", rows)
    with open(out_dir / f"summary_{tag}.json", "w") as f:
        json.dump(summary, f, indent=2)
    if window_snapshots:
        write_jsonl(out_dir / f"windows_{tag}.jsonl", window_snapshots)
        log.info("wrote %d window snapshots to windows_%s.jsonl", len(window_snapshots), tag)
    log.info("done. summary=%s", summary)


if __name__ == "__main__":
    main()
