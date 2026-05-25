"""Experiment: Temporal Pair False Positive Analysis.

Specifically designed to demonstrate the typed false positive filtering value:
- For each entity in TimeQA, use Q(entity, T1) as warmup, Q(entity, T2) as test
- These pairs have high cosine similarity (same structure, same entity) BUT different answers
- Semantic cache would serve wrong answers (temporal FP)
- Typed TIME matching should correctly reject (T1 ≠ T2)

Key metric: for temporal pairs with CHANGED answers (A1 ≠ A2):
  - Semantic cache FP rate: fraction where cosine >= sem_threshold AND F1 would be low
  - Typed cache FP rate: fraction where typed hit AND F1 = 0

Usage:
    python -m experiments.exp_temporal_pairs \\
        --limit 500 \\
        --backend openai_compat --model gpt-4o-mini \\
        --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --encoder-type openai --embedding-model text-embedding-3-small \\
        --out results/exp_fp_temporal
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.metrics import f1_score
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from data_pipeline.common import build_loader, take, QAExample
from experiments.common import build_pipeline, direct_inject_warmup

log = logging.getLogger("exp_tp")

BUCKETS = [
    ("[0.00-0.70)", 0.00, 0.70),
    ("[0.70-0.80)", 0.70, 0.80),
    ("[0.80-0.90)", 0.80, 0.90),
    ("[0.90-0.95)", 0.90, 0.95),
    ("[0.95-1.00]", 0.95, 1.01),
]


def bucket_label(c: float) -> str:
    for label, lo, hi in BUCKETS:
        if lo <= c < hi:
            return label
    return "[0.95-1.00]"


@dataclass
class TemporalPair:
    warmup: QAExample  # Q(entity, T1) → A1
    test: QAExample    # Q(entity, T2) → A2
    answer_changed: bool  # A1 ≠ A2 (different answers across time)


def base_question(q: str) -> str:
    """Strip time expressions to get the base (entity + role) question."""
    q = re.sub(
        r'\s+(before|after|between|in|from|until|since|during)\s+\w+.*$',
        '', q, flags=re.IGNORECASE
    ).strip()
    q = re.sub(r'\s+\d{4}\b.*$', '', q).strip()
    return q[:80]


def build_temporal_pairs(examples: list[QAExample], max_pairs: int) -> list[TemporalPair]:
    """Group TimeQA examples by entity+question-type, create temporal pairs."""
    groups: dict[str, list[QAExample]] = defaultdict(list)
    for ex in examples:
        key = base_question(ex.question)
        if key:
            groups[key].append(ex)

    pairs: list[TemporalPair] = []
    for key, variants in groups.items():
        if len(variants) < 2:
            continue
        for i in range(len(variants) - 1):
            w = variants[i]
            t = variants[i + 1]
            if not w.answers or not t.answers:
                continue
            # Check if answers are different (genuine temporal change)
            w_ans = set(a.lower().strip() for a in w.answers if a)
            t_ans = set(a.lower().strip() for a in t.answers if a)
            changed = not bool(w_ans & t_ans)  # no overlap = answers changed
            pairs.append(TemporalPair(warmup=w, test=t, answer_changed=changed))
            if len(pairs) >= max_pairs:
                return pairs
    return pairs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=500,
                   help="Max number of TimeQA examples to load (for pair construction)")
    p.add_argument("--max-pairs", type=int, default=300)
    p.add_argument("--sim-threshold", type=float, default=0.8,
                   help="Typed lookup similarity threshold")
    p.add_argument("--sem-threshold", type=float, default=0.75,
                   help="Threshold to declare a semantic cache hit (query-to-query cosine)")
    p.add_argument("--capacity", type=int, default=1000)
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
    p.add_argument("--out", default="results/exp_fp_temporal")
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

    log.info("Loading TimeQA data...")
    loader = build_loader("timeqa")
    all_examples = take(loader(limit=args.limit), args.limit)
    pairs = build_temporal_pairs(all_examples, max_pairs=args.max_pairs)
    log.info(
        "Built %d temporal pairs: %d with changed answers, %d with same answers",
        len(pairs),
        sum(1 for p in pairs if p.answer_changed),
        sum(1 for p in pairs if not p.answer_changed),
    )

    warmup_examples = [p.warmup for p in pairs]
    test_pairs = pairs

    log.info("Direct-gold warmup: injecting %d entries...", len(warmup_examples))
    injected = direct_inject_warmup(bundle.pipeline, warmup_examples,
                                    inject_count=len(warmup_examples))
    log.info("Cache size after warmup: %d", len(bundle.cache.entries))

    # Snapshot warmup embeddings
    warmup_entries = {
        eid: (entry.query_embedding.copy(), entry.answer)
        for eid, entry in bundle.cache.entries.items()
    }
    warmup_q_embs = np.stack([v[0] for v in warmup_entries.values()])  # (W, D)
    warmup_answers = [v[1] for v in warmup_entries.values()]

    pipe = bundle.pipeline
    rows: list[dict] = []

    for idx, pair in enumerate(test_pairs):
        ex = pair.test

        # Encode test query
        q_emb = np.asarray(bundle.text_enc.encode([ex.question])[0], dtype=np.float32)

        # Best semantic cosine to warmup entries
        norms_w = np.linalg.norm(warmup_q_embs, axis=1, keepdims=True)
        norms_q = float(np.linalg.norm(q_emb))
        if norms_q < 1e-9 or warmup_q_embs.shape[0] == 0:
            best_sem_cos = 0.0
            best_warmup_q = ""
            best_sem_answer = ""
        else:
            cosines = (warmup_q_embs @ q_emb) / (norms_w.squeeze() * norms_q + 1e-9)
            best_idx = int(np.argmax(cosines))
            best_sem_cos = float(cosines[best_idx])
            best_warmup_q = list(warmup_entries.values())[best_idx][0].tolist()
            best_sem_answer = warmup_answers[best_idx]

        semantic_hit = best_sem_cos >= args.sem_threshold
        f1_semantic = f1_score(best_sem_answer, ex.answers) if semantic_hit else None
        sem_fp = semantic_hit and (f1_semantic is not None) and f1_semantic < 0.3

        # Typed AttrHC lookup (no generation)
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
        typed_answer = lookup.answer if typed_hit else ""
        f1_typed = f1_score(typed_answer, ex.answers) if typed_hit else None
        typed_fp = typed_hit and (f1_typed is not None) and f1_typed < 0.3

        # Key comparison: semantic FP but typed correctly rejects
        typed_catches_sem_fp = sem_fp and not typed_hit
        # Extra: typed creates FP that semantic would not
        subgoal_fp = typed_hit and not semantic_hit

        # Subgoal types in decomposed test query
        sg_types = [sg.type.value if hasattr(sg.type, 'value') else str(sg.type)
                    for sg in decomp.sub_goals]

        row = {
            "idx": idx,
            "warmup_qid": pair.warmup.qid,
            "test_qid": pair.test.qid,
            "warmup_q": pair.warmup.question,
            "test_q": ex.question,
            "warmup_a": pair.warmup.answers,
            "test_a": ex.answers,
            "answer_changed": pair.answer_changed,
            # Semantic cache metrics
            "best_sem_cos": round(best_sem_cos, 4),
            "sem_bucket": bucket_label(best_sem_cos),
            "semantic_hit": semantic_hit,
            "f1_semantic": round(f1_semantic, 4) if f1_semantic is not None else None,
            "sem_fp": sem_fp,  # semantic would serve wrong answer
            # Typed AttrHC metrics
            "typed_state": typed_state_str,
            "typed_hit": typed_hit,
            "f1_typed": round(f1_typed, 4) if f1_typed is not None else None,
            "typed_fp": typed_fp,  # typed serves wrong answer
            # Comparison
            "typed_catches_sem_fp": typed_catches_sem_fp,  # typed saves us from sem FP
            "subgoal_fp": subgoal_fp,  # typed creates extra FP (below sem threshold)
            "sg_types": sg_types,
            "has_time_sg": "time" in sg_types,
            "elapsed_ms": round(elapsed_ms, 1),
        }
        rows.append(row)

        if (idx + 1) % 50 == 0:
            n_sem_fp = sum(1 for r in rows if r["sem_fp"])
            n_typed_catches = sum(1 for r in rows if r["typed_catches_sem_fp"])
            n_typed_fp = sum(1 for r in rows if r["typed_fp"])
            n_subgoal_fp = sum(1 for r in rows if r["subgoal_fp"])
            n_changed = sum(1 for r in rows if r["answer_changed"])
            n_sem_hit = sum(1 for r in rows if r["semantic_hit"])
            n_typed_hit = sum(1 for r in rows if r["typed_hit"])
            log.info(
                "[%d/%d] answer_changed=%d  sem_hits=%d  typed_hits=%d  "
                "sem_fp=%d  typed_catches=%d  subgoal_fp=%d",
                idx + 1, len(test_pairs),
                n_changed, n_sem_hit, n_typed_hit,
                n_sem_fp, n_typed_catches, n_subgoal_fp,
            )

    # ── Summary ──────────────────────────────────────────────────────────────
    n = len(rows)
    n_changed = sum(1 for r in rows if r["answer_changed"])
    n_same = n - n_changed

    # Focus on "changed answer" pairs (the interesting case)
    changed_rows = [r for r in rows if r["answer_changed"]]
    n_c = max(1, len(changed_rows))
    sem_hit_c = sum(1 for r in changed_rows if r["semantic_hit"])
    typed_hit_c = sum(1 for r in changed_rows if r["typed_hit"])
    sem_fp_c = sum(1 for r in changed_rows if r["sem_fp"])
    typed_fp_c = sum(1 for r in changed_rows if r["typed_fp"])
    typed_catches_c = sum(1 for r in changed_rows if r["typed_catches_sem_fp"])
    subgoal_fp_c = sum(1 for r in changed_rows if r["subgoal_fp"])

    # Bucket breakdown for changed-answer pairs
    bucket_table: dict = {}
    for label, _, _ in BUCKETS:
        bucket_r = [r for r in changed_rows if r["sem_bucket"] == label]
        n_b = len(bucket_r)
        if n_b == 0:
            continue
        th = sum(1 for r in bucket_r if r["typed_hit"])
        sh = sum(1 for r in bucket_r if r["semantic_hit"])
        sfp = sum(1 for r in bucket_r if r["sem_fp"])
        tfp = sum(1 for r in bucket_r if r["typed_fp"])
        tc = sum(1 for r in bucket_r if r["typed_catches_sem_fp"])
        sfp_c = sum(1 for r in bucket_r if r["subgoal_fp"])
        bucket_table[label] = {
            "n": n_b,
            "sem_hit_rate": round(sh / n_b, 4),
            "typed_hit_rate": round(th / n_b, 4),
            "sem_fp_n": sfp,
            "sem_fp_rate_of_hits": round(sfp / max(1, sh), 4),
            "typed_fp_n": tfp,
            "typed_fp_rate_of_hits": round(tfp / max(1, th), 4),
            "typed_catches_sem_fp_n": tc,
            "subgoal_fp_n": sfp_c,
        }

    summary = {
        "n_pairs": n,
        "n_changed_answer": n_changed,
        "n_same_answer": n_same,
        "sem_threshold": args.sem_threshold,
        "typed_sim_threshold": args.sim_threshold,
        "changed_answer_pairs": {
            "n": n_c,
            "sem_hit_rate": round(sem_hit_c / n_c, 4),
            "typed_hit_rate": round(typed_hit_c / n_c, 4),
            "sem_fp_count": sem_fp_c,
            "sem_fp_rate_of_sem_hits": round(sem_fp_c / max(1, sem_hit_c), 4),
            "typed_fp_count": typed_fp_c,
            "typed_fp_rate_of_typed_hits": round(typed_fp_c / max(1, typed_hit_c), 4),
            "typed_catches_sem_fp_count": typed_catches_c,
            "subgoal_fp_count": subgoal_fp_c,
        },
        "bucket_table_changed_answers": bucket_table,
        "config": vars(args),
    }

    out_dir = ensure_dir(Path(args.out))
    write_jsonl(out_dir / "per_pair.jsonl", rows)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Print report
    print(f"\n=== Temporal Pair False Positive Analysis ===")
    print(f"Total pairs: {n}  |  Changed answer: {n_changed} ({n_changed/n:.1%})  Same: {n_same}")
    print(f"\n--- Focus: {n_changed} pairs with CHANGED answers (temporal FPs) ---")
    print(f"Sem threshold={args.sem_threshold}  Typed threshold={args.sim_threshold}")
    print(f"  Semantic cache hits:    {sem_hit_c}/{n_c} ({sem_hit_c/n_c:.1%})")
    print(f"  Semantic FPs (wrong ans): {sem_fp_c}/{max(1,sem_hit_c)} ({sem_fp_c/max(1,sem_hit_c):.1%} of sem hits)")
    print(f"  Typed cache hits:       {typed_hit_c}/{n_c} ({typed_hit_c/n_c:.1%})")
    print(f"  Typed FPs (wrong ans):  {typed_fp_c}/{max(1,typed_hit_c)} ({typed_fp_c/max(1,typed_hit_c):.1%} of typed hits)")
    print(f"  Typed CATCHES sem FP:   {typed_catches_c} (sem would hit wrong, typed correctly abstains)")
    print(f"  Subgoal FPs (below sem threshold): {subgoal_fp_c}")

    if bucket_table:
        print(f"\n=== Bucket Breakdown (changed-answer pairs only) ===")
        print(f"{'bucket':<16} {'n':>5} {'sem_hr':>8} {'sem_fp%':>9} {'typed_hr':>9} "
              f"{'typed_fp%':>10} {'typed_catches':>14}")
        for label, _, _ in BUCKETS:
            if label not in bucket_table:
                continue
            s = bucket_table[label]
            print(
                f"{label:<16} {s['n']:>5} {s['sem_hit_rate']:>8.3f} "
                f"{s['sem_fp_rate_of_hits']:>9.3f} {s['typed_hit_rate']:>9.3f} "
                f"{s['typed_fp_rate_of_hits']:>10.3f} {s['typed_catches_sem_fp_n']:>14}"
            )

    log.info("Written to %s", out_dir)


if __name__ == "__main__":
    main()
