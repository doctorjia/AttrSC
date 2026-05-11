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

from experiments.common import build_pipeline, seed_db_from_examples, warmup_cache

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
    p.add_argument("--backend", default="mock")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--out", default="results/exp1")
    p.add_argument("--warmup", type=int, default=50, help="number of warmup queries before timed run")
    p.add_argument("--data-path", default=None, help="local jsonl path (CRAG)")
    p.add_argument("--encoder-type", default="local", choices=["local", "openai"])
    p.add_argument("--embedding-model", default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url", default="https://api.openai.com/v1")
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
    cache_cfg = CacheConfig(max_capacity=capacity)
    llm_cfg = LLMConfig(
        backend=args.backend,
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )
    bundle = build_pipeline(encoder_cfg, cache_cfg, llm_cfg)
    bundle.pipeline.top_k = args.top_k

    loader = build_loader(args.dataset)
    kw: dict = {}
    if args.split:
        kw["split"] = args.split
    if args.dataset == "crag" and args.data_path:
        kw["path"] = args.data_path
    examples = take(loader(limit=args.limit, **kw), args.limit)

    log.info("seeding ContentDB with %d examples...", len(examples))
    seed_db_from_examples(bundle.db, bundle.text_enc, examples)

    if args.warmup > 0 and args.cache == "on":
        log.info("warming up cache with %d queries...", args.warmup)
        warmup_cache(bundle.pipeline, examples, warmup_queries=args.warmup)

    lat = LatencyTracker()
    em_sum = f1_sum = asr_sum = hcvr_sum = 0.0
    rows: list[dict] = []
    cache_states = {"cache_all": 0, "cache_partial": 0, "cache_none": 0}

    for ex in examples:
        t0 = time.time()
        result = bundle.pipeline.run(ex.question)
        lat.record((time.time() - t0) * 1000.0)
        em = exact_match(result.answer, ex.answers)
        f1 = f1_score(result.answer, ex.answers)
        em_sum += em
        f1_sum += f1
        asr_sum += result.asr
        hcvr_sum += result.hcvr
        cache_states[result.state] = cache_states.get(result.state, 0) + 1
        rows.append({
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
        })

    n = max(1, len(examples))
    summary = {
        "dataset": args.dataset,
        "n": n,
        "em": em_sum / n,
        "f1": f1_sum / n,
        "asr": asr_sum / n,
        "hcvr": hcvr_sum / n,
        "cache_state_counts": cache_states,
        "cache_hit_rate": (cache_states.get("cache_all", 0) + cache_states.get("cache_partial", 0)) / n,
        "latency": lat.quantiles(),
        "config": vars(args),
    }
    out_dir = ensure_dir(Path(args.out) / args.dataset)
    write_jsonl(out_dir / f"per_query_{args.cache}.jsonl", rows)
    with open(out_dir / f"summary_{args.cache}.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("done. summary=%s", summary)


if __name__ == "__main__":
    main()
