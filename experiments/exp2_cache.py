"""Experiment 2: Cache-strategy ablation (PDF slide 24).

Compares AttrHC vs LRU/LFU/FIFO/Semantic/FIFO+diversity/Proximity on the same
QA stream, scoring:
- cache hit rate
- post-cache answer quality (EM/F1) on hit
- latency saved by hits

Each baseline is wrapped in a thin runner that, on a miss, falls back to the
underlying RAG pipeline (without cache writeback).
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

from baselines.cache import (
    CacheBaseline,
    DiverseFIFOCache,
    FIFOCache,
    LFUCache,
    LRUCache,
    ProximityCache,
    SemanticCache,
)
from data_pipeline.common import build_loader, take

from experiments.common import build_pipeline, seed_db_from_examples

log = logging.getLogger("exp2")


BASELINE_FACTORIES = {
    "lru": lambda cap: LRUCache(capacity=cap),
    "lfu": lambda cap: LFUCache(capacity=cap),
    "fifo": lambda cap: FIFOCache(capacity=cap),
    "semantic": lambda cap: SemanticCache(capacity=cap, threshold=0.85),
    "fifo_div": lambda cap: DiverseFIFOCache(capacity=cap, threshold=0.85),
    "proximity": lambda cap: ProximityCache(capacity=cap, threshold=0.8),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["crag", "popqa", "hotpotqa", "timeqa", "loong", "natural_questions", "msmarco", "triviaqa", "pubmed_qa", "quora_qp", "eli5"])
    p.add_argument("--split", default=None)
    p.add_argument("--limit", type=int, default=200)
    p.add_argument(
        "--strategy",
        required=True,
        choices=["attrhc", "lru", "lfu", "fifo", "semantic", "fifo_div", "proximity", "none"],
    )
    p.add_argument("--capacity", type=int, default=500)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="mock")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--out", default="results/exp2")
    p.add_argument("--data-path", default=None)
    p.add_argument("--encoder-type", default="local", choices=["local", "openai"])
    p.add_argument("--embedding-model", default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url", default="https://api.openai.com/v1")
    return p.parse_args()


def run_with_baseline(args, baseline: CacheBaseline) -> dict:
    encoder_cfg = EncoderConfig(
        text_model=args.text_model,
        encoder_type=args.encoder_type,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
        embedding_model=args.embedding_model,
    )
    cache_cfg = CacheConfig(max_capacity=0)  # disable AttrHC cache; baseline replaces it
    llm_cfg = LLMConfig(
        backend=args.backend,
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )
    bundle = build_pipeline(encoder_cfg, cache_cfg, llm_cfg)
    bundle.pipeline.top_k = args.top_k
    bundle.pipeline.write_back = False

    loader = build_loader(args.dataset)
    kw: dict = {}
    if args.split:
        kw["split"] = args.split
    if args.dataset == "crag" and args.data_path:
        kw["path"] = args.data_path
    examples = take(loader(limit=args.limit, **kw), args.limit)

    seed_db_from_examples(bundle.db, bundle.text_enc, examples)

    lat = LatencyTracker()
    em_sum = f1_sum = 0.0
    rows: list[dict] = []
    for ex in examples:
        t0 = time.time()
        q_emb = bundle.text_enc.encode([ex.question])[0]
        cached = baseline.lookup(ex.question, q_emb)
        if cached is not None:
            answer, state = cached, "hit"
        else:
            res = bundle.pipeline.run(ex.question)
            answer, state = res.answer, "miss"
            baseline.insert(ex.question, q_emb, answer)
        elapsed = (time.time() - t0) * 1000.0
        lat.record(elapsed)
        em = exact_match(answer, ex.answers)
        f1 = f1_score(answer, ex.answers)
        em_sum += em
        f1_sum += f1
        rows.append({
            "qid": ex.qid,
            "question": ex.question,
            "state": state,
            "answer": answer,
            "gold": ex.answers,
            "em": em,
            "f1": f1,
            "latency_ms": elapsed,
        })

    n = max(1, len(examples))
    return {
        "strategy": baseline.name,
        "n": n,
        "hit_rate": baseline.stats.hit_rate,
        "em": em_sum / n,
        "f1": f1_sum / n,
        "latency": lat.quantiles(),
        "stats": vars(baseline.stats),
        "rows": rows,
    }


def run_attrhc(args) -> dict:
    """The main system: replicates Exp1 but only reports cache-relevant numbers."""
    encoder_cfg = EncoderConfig(
        text_model=args.text_model,
        encoder_type=args.encoder_type,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
        embedding_model=args.embedding_model,
    )
    cache_cfg = CacheConfig(max_capacity=args.capacity)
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
    seed_db_from_examples(bundle.db, bundle.text_enc, examples)

    lat = LatencyTracker()
    em_sum = f1_sum = 0.0
    rows: list[dict] = []
    states = {"cache_all": 0, "cache_partial": 0, "cache_none": 0}
    for ex in examples:
        t0 = time.time()
        res = bundle.pipeline.run(ex.question)
        elapsed = (time.time() - t0) * 1000.0
        lat.record(elapsed)
        em = exact_match(res.answer, ex.answers)
        f1 = f1_score(res.answer, ex.answers)
        em_sum += em
        f1_sum += f1
        states[res.state] = states.get(res.state, 0) + 1
        rows.append({
            "qid": ex.qid,
            "question": ex.question,
            "state": res.state,
            "answer": res.answer,
            "gold": ex.answers,
            "em": em,
            "f1": f1,
            "asr": res.asr,
            "hcvr": res.hcvr,
            "latency_ms": elapsed,
        })

    n = max(1, len(examples))
    return {
        "strategy": "attrhc",
        "n": n,
        "hit_rate": (states.get("cache_all", 0) + states.get("cache_partial", 0)) / n,
        "state_counts": states,
        "em": em_sum / n,
        "f1": f1_sum / n,
        "latency": lat.quantiles(),
        "rows": rows,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args()
    set_seed(args.seed)

    if args.strategy == "attrhc":
        summary = run_attrhc(args)
    elif args.strategy == "none":
        # disable cache entirely — useful as RAG-only baseline
        summary = run_with_baseline(args, FIFOCache(capacity=0))
        summary["strategy"] = "none"
    else:
        baseline = BASELINE_FACTORIES[args.strategy](args.capacity)
        summary = run_with_baseline(args, baseline)

    rows = summary.pop("rows", [])
    out_dir = ensure_dir(Path(args.out) / args.dataset)
    write_jsonl(out_dir / f"per_query_{args.strategy}.jsonl", rows)
    with open(out_dir / f"summary_{args.strategy}.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("done %s", summary)


if __name__ == "__main__":
    main()
