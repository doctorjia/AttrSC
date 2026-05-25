"""Experiment: Typed False Positive Rate Analysis.

Measures how often AttrHC's typed sub-goal matching serves a cached answer when the
matched warmup query is semantically dissimilar to the test query (cosine < threshold).

For each test query we compute:
  - best_semantic_cosine: max cosine(q_test_emb, entry.query_emb) over all warmup cache entries
                          → what a pure semantic cache would see as its best candidate
  - semantic_hit: best_semantic_cosine >= --sem-threshold (would semantic cache serve it?)
  - typed_state:  result of AttrHC's full typed lookup (ALL / PARTIAL / NONE)

Then we bucket results by best_semantic_cosine and report:
  - typed hit rate in each bucket
  - semantic hit rate in each bucket
  - F1 of typed-served answer in each bucket (false positive rate = f1==0 fraction)

Key findings expected:
  - typed_hit but NOT semantic_hit → "sub-goal false positive" (entity match without query match)
  - These sub-goal false positives have F1 ≈ 0 (wrong cached answer served)

Usage:
    python -m experiments.exp_false_positive \\
        --dataset hotpotqa --limit 500 \\
        --warmup-split 0.3 \\
        --backend openai_compat --model gpt-4o-mini \\
        --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --encoder-type openai --embedding-model text-embedding-3-small \\
        --out results/exp_fp
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.metrics import f1_score
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from data_pipeline.common import build_loader, take
from experiments.common import build_pipeline, direct_inject_warmup

log = logging.getLogger("exp_fp")

# Cosine similarity buckets: (label, lo, hi)
BUCKETS = [
    ("[0.00-0.50)", 0.00, 0.50),
    ("[0.50-0.65)", 0.50, 0.65),
    ("[0.65-0.75)", 0.65, 0.75),
    ("[0.75-0.85)", 0.75, 0.85),
    ("[0.85-0.95)", 0.85, 0.95),
    ("[0.95-1.00]", 0.95, 1.01),
]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def bucket_label(c: float) -> str:
    for label, lo, hi in BUCKETS:
        if lo <= c < hi:
            return label
    return "[0.95-1.00]"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="hotpotqa",
                   choices=["crag", "popqa", "hotpotqa", "timeqa", "natural_questions", "triviaqa"])
    p.add_argument("--split", default=None)
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--warmup-split", type=float, default=0.3,
                   help="Fraction of examples used for warmup (held out from evaluation)")
    p.add_argument("--sim-threshold", type=float, default=0.8,
                   help="Typed lookup similarity threshold (AttrHC's sim_threshold)")
    p.add_argument("--sem-threshold", type=float, default=0.80,
                   help="Threshold to declare a 'semantic cache hit' (query-to-query cosine)")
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
    p.add_argument("--encoder-type", default="local", choices=["local", "openai"])
    p.add_argument("--embedding-model", default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url", default="https://api.openai.com/v1")
    p.add_argument("--data-path", default=None)
    p.add_argument("--out", default="results/exp_fp")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args()
    set_seed(args.seed)

    encoder_cfg = EncoderConfig(
        text_model=args.text_model,
        encoder_type=args.encoder_type,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
        embedding_model=args.embedding_model,
    )
    cache_cfg = CacheConfig(
        max_capacity=args.capacity,
        skyline_mode="linear",
        similarity_threshold=args.sim_threshold,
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
    bundle = build_pipeline(encoder_cfg, cache_cfg, llm_cfg, decomp_llm_cfg)
    bundle.pipeline.top_k = args.top_k

    loader = build_loader(args.dataset)
    kw: dict = {}
    if args.split:
        kw["split"] = args.split
    if args.data_path:
        kw["path"] = args.data_path
    all_examples = take(loader(limit=args.limit, **kw), args.limit)

    warmup_split = max(0.0, min(0.99, args.warmup_split))
    n_warmup = int(len(all_examples) * warmup_split)
    warmup_corpus = all_examples[:n_warmup]
    test_examples = all_examples[n_warmup:]
    log.info("warmup=%d  test=%d", len(warmup_corpus), len(test_examples))

    # ContentDB seeding is skipped: this experiment only probes the cache (no retrieval/generation).
    # Warmup injection + cache lookup do not require ContentDB.

    log.info("Direct-gold warmup: injecting %d entries...", len(warmup_corpus))
    injected = direct_inject_warmup(bundle.pipeline, warmup_corpus, inject_count=len(warmup_corpus))
    log.info("Cache size after warmup: %d", len(bundle.cache.entries))

    # Snapshot warmup cache: {entry_id -> (query_embedding, answer)}
    warmup_entries = {
        eid: (entry.query_embedding.copy(), entry.answer)
        for eid, entry in bundle.cache.entries.items()
    }
    warmup_q_embs = np.stack([v[0] for v in warmup_entries.values()])  # (W, D)
    warmup_answers = [v[1] for v in warmup_entries.values()]
    log.info("Warmup embedding matrix: %s", warmup_q_embs.shape)

    rows: list[dict] = []

    pipe = bundle.pipeline

    for idx, ex in enumerate(test_examples):
        # ── Encode test query ───────────────────────────────────────────────────
        q_emb = bundle.text_enc.encode([ex.question])[0]
        q_emb = np.asarray(q_emb, dtype=np.float32)

        # ── Semantic best match across warmup cache entries ─────────────────────
        norms_w = np.linalg.norm(warmup_q_embs, axis=1, keepdims=True)
        norms_q = float(np.linalg.norm(q_emb))
        if norms_q < 1e-9 or warmup_q_embs.shape[0] == 0:
            best_sem_cos = 0.0
            best_sem_answer = ""
        else:
            cosines = (warmup_q_embs @ q_emb) / (norms_w.squeeze() * norms_q + 1e-9)
            best_idx = int(np.argmax(cosines))
            best_sem_cos = float(cosines[best_idx])
            best_sem_answer = warmup_answers[best_idx]

        semantic_hit = best_sem_cos >= args.sem_threshold
        f1_semantic = f1_score(best_sem_answer, ex.answers) if semantic_hit else None

        # ── Typed AttrHC probe (decompose + encode + lookup, NO generation) ─────
        # Avoids LLM generation cost for cache_none queries (~70% of queries).
        t0 = time.time()
        decomp = pipe._get_cached_decomp(ex.question)
        if decomp is None:
            decomp = pipe.decomposer(ex.question)
            pipe._cache_decomp(ex.question, decomp)
        sg_emb = pipe._encode_sub_goals(decomp.sub_goals)
        lookup = bundle.cache.lookup(decomp, sub_goal_embeddings=sg_emb)
        elapsed_ms = (time.time() - t0) * 1000.0

        typed_state_str = f"cache_{lookup.state.value}" if hasattr(lookup.state, "value") else str(lookup.state)
        typed_hit = lookup.state.value in ("all", "partial")
        typed_cached_answer = lookup.answer if typed_hit else ""
        f1_typed = f1_score(typed_cached_answer, ex.answers) if typed_hit else None

        # Sub-goal false positive: typed hit BUT semantic would NOT hit
        subgoal_fp = typed_hit and not semantic_hit

        row = {
            "idx": idx,
            "qid": ex.qid,
            "question": ex.question,
            "gold": ex.answers,
            # semantic cache metrics
            "best_sem_cos": round(best_sem_cos, 4),
            "sem_bucket": bucket_label(best_sem_cos),
            "semantic_hit": semantic_hit,
            "f1_semantic": round(f1_semantic, 4) if f1_semantic is not None else None,
            # typed AttrHC metrics
            "typed_state": typed_state_str,
            "typed_hit": typed_hit,
            "f1_typed": round(f1_typed, 4) if f1_typed is not None else None,
            # diagnosis
            "subgoal_fp": subgoal_fp,  # typed hit but below semantic threshold → false positive
            "elapsed_ms": round(elapsed_ms, 1),
        }
        rows.append(row)

        if (idx + 1) % 50 == 0:
            n_typed_hits = sum(1 for r in rows if r["typed_hit"])
            n_sem_hits = sum(1 for r in rows if r["semantic_hit"])
            n_fp = sum(1 for r in rows if r["subgoal_fp"])
            log.info(
                "[%d/%d] typed_hits=%d  sem_hits=%d  subgoal_fp=%d  fp_rate=%.1f%%",
                idx + 1, len(test_examples),
                n_typed_hits, n_sem_hits, n_fp,
                100.0 * n_fp / max(1, n_typed_hits),
            )

    # ── Summary ─────────────────────────────────────────────────────────────────

    n = len(rows)
    n_typed = sum(1 for r in rows if r["typed_hit"])
    n_sem = sum(1 for r in rows if r["semantic_hit"])
    n_fp = sum(1 for r in rows if r["subgoal_fp"])

    # Per-bucket breakdown
    bucket_stats: dict[str, dict] = defaultdict(lambda: {
        "n": 0, "typed_hits": 0, "sem_hits": 0, "subgoal_fps": 0,
        "typed_f1_sum": 0.0, "typed_f1_zero": 0, "sem_f1_sum": 0.0,
    })
    for r in rows:
        b = r["sem_bucket"]
        bucket_stats[b]["n"] += 1
        if r["typed_hit"]:
            bucket_stats[b]["typed_hits"] += 1
            f1t = r["f1_typed"] or 0.0
            bucket_stats[b]["typed_f1_sum"] += f1t
            if f1t == 0.0:
                bucket_stats[b]["typed_f1_zero"] += 1
        if r["semantic_hit"]:
            bucket_stats[b]["sem_hits"] += 1
            if r["f1_semantic"] is not None:
                bucket_stats[b]["sem_f1_sum"] += r["f1_semantic"]
        if r["subgoal_fp"]:
            bucket_stats[b]["subgoal_fps"] += 1

    bucket_table = {}
    for label, _, _ in BUCKETS:
        s = bucket_stats[label]
        n_b = s["n"]
        typed_h = s["typed_hits"]
        sem_h = s["sem_hits"]
        fp = s["subgoal_fps"]
        bucket_table[label] = {
            "n": n_b,
            "typed_hit_rate": round(typed_h / max(1, n_b), 4),
            "sem_hit_rate": round(sem_h / max(1, n_b), 4),
            "subgoal_fp_n": fp,
            "subgoal_fp_rate_of_typed": round(fp / max(1, typed_h), 4),
            "typed_mean_f1": round(s["typed_f1_sum"] / max(1, typed_h), 4),
            "typed_f1_zero_rate": round(s["typed_f1_zero"] / max(1, typed_h), 4),
        }

    # Overall F1 comparison: what if we served semantic cache (when it would hit)?
    typed_f1_mean_on_hits = sum(r["f1_typed"] or 0.0 for r in rows if r["typed_hit"]) / max(1, n_typed)
    sem_f1_mean_on_hits = (
        sum(r["f1_semantic"] for r in rows if r["f1_semantic"] is not None)
        / max(1, n_sem)
    ) if n_sem > 0 else float("nan")

    summary = {
        "dataset": args.dataset,
        "n_test": n,
        "n_warmup": len(warmup_corpus),
        "injected_warmup": injected,
        "sem_threshold": args.sem_threshold,
        "typed_sim_threshold": args.sim_threshold,
        # Overall rates
        "typed_hit_rate": round(n_typed / max(1, n), 4),
        "sem_hit_rate": round(n_sem / max(1, n), 4),
        "subgoal_fp_count": n_fp,
        "subgoal_fp_rate_of_typed": round(n_fp / max(1, n_typed), 4),
        # Quality
        "typed_mean_f1_on_hits": round(typed_f1_mean_on_hits, 4),
        "sem_mean_f1_on_hits": round(sem_f1_mean_on_hits, 4),
        # Bucket breakdown
        "bucket_table": bucket_table,
        "config": vars(args),
    }

    out_dir = ensure_dir(Path(args.out) / args.dataset)
    write_jsonl(out_dir / "per_query.jsonl", rows)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Pretty print
    print(f"\n=== False Positive Analysis: {args.dataset} ===")
    print(f"Test queries: {n}  Warmup entries: {injected}")
    print(f"Sem threshold: {args.sem_threshold}  Typed threshold: {args.sim_threshold}")
    print(f"\nOverall: typed_hit={n_typed}({summary['typed_hit_rate']:.1%})  "
          f"sem_hit={n_sem}({summary['sem_hit_rate']:.1%})  "
          f"subgoal_fp={n_fp}({summary['subgoal_fp_rate_of_typed']:.1%} of typed hits)")

    print("\n=== Bucket Breakdown (by query-to-query cosine) ===")
    print(f"{'bucket':<18} {'n':>5} {'typed_hr':>9} {'sem_hr':>9} "
          f"{'fp_n':>6} {'fp/typed':>9} {'typed_f1':>9} {'f1=0 %':>8}")
    for label, _, _ in BUCKETS:
        s = bucket_table[label]
        print(f"{label:<18} {s['n']:>5} {s['typed_hit_rate']:>9.3f} {s['sem_hit_rate']:>9.3f} "
              f"{s['subgoal_fp_n']:>6} {s['subgoal_fp_rate_of_typed']:>9.3f} "
              f"{s['typed_mean_f1']:>9.4f} {s['typed_f1_zero_rate']:>8.3f}")

    log.info("Results written to %s", out_dir)


if __name__ == "__main__":
    main()
