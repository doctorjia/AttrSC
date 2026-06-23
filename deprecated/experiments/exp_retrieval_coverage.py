"""Motivation Experiment: PlainRAG Retrieval Coverage Analysis.

Shows that PlainRAG's semantic retrieval fails to cover all necessary
evidence for multi-constraint questions, even with generous top-K budgets.

Key metric: gold_recall = |retrieved ∩ gold_docs| / |gold_docs|
  where gold_docs are HotpotQA's annotated supporting facts (the passages
  that are actually required to answer the question correctly).

Expected result:
  - 1-dim questions: gold_recall relatively high (~60-70% with top-5)
  - 2-dim questions: gold_recall drops (harder to cover both gold docs)
  - 3-4-dim questions: gold_recall drops further, all_covered rate collapses

Also reports per-constraint-dimension missed coverage:
  For each constraint dimension D in the query, which gold docs support D,
  and what fraction does PlainRAG miss?  This pinpoints WHICH constraint
  dimension's evidence PlainRAG systematically fails to retrieve.

No LLM calls required — only embedding retrieval + exact title matching.

Usage:
    python -m experiments.exp_retrieval_coverage \\
        --limit 2000 \\
        --per-stratum 100 \\
        --top-k-list 3 5 10 20 \\
        --encoder-type openai --embedding-model text-embedding-3-small \\
        --out results/exp_retrieval_coverage
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import FrozenSet

import numpy as np

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from data_pipeline.common import QAExample, build_loader, take
from experiments.common import build_pipeline, seed_db_from_examples

# Reuse annotation helpers from exp_motivation
from deprecated.experiments.exp_motivation import (
    label_constraints,
    stratum_label,
    STRATA_ORDER,
    N_DIMS,
)

log = logging.getLogger("exp_coverage")


# ── Gold-doc title extraction ─────────────────────────────────────────────────

def passage_title(text: str) -> str:
    """Extract Wikipedia title from a passage stored as 'Title: sentences...'"""
    idx = text.find(": ")
    return text[:idx].strip() if idx > 0 else text[:60].strip()


# ── Per-dimension gold-doc annotation ────────────────────────────────────────

def annotate_doc_dims(text: str, nlp) -> FrozenSet[str]:
    """Annotate which constraint dimensions a passage's content covers."""
    return label_constraints(text[:400], nlp)   # first 400 chars is enough


# ── Retrieval coverage for one example ───────────────────────────────────────

def coverage_at_k(
    ex: QAExample,
    retriever,
    text_enc,
    k: int,
) -> dict:
    """Retrieve top-k for ex and compute gold recall."""
    hits = retriever.retrieve_with_seed(ex.question, seed_ids=[], top_k=k)
    retrieved_titles = {passage_title(d.text) for d, _ in hits}
    retrieved_ranks  = {}
    for rank, (d, _) in enumerate(hits):
        t = passage_title(d.text)
        if t not in retrieved_ranks:
            retrieved_ranks[t] = rank + 1      # 1-indexed

    gold_titles = set(ex.gold_doc_ids)
    hit_titles  = retrieved_titles & gold_titles

    n_gold = max(1, len(gold_titles))
    gold_recall  = len(hit_titles) / n_gold
    all_covered  = int(len(hit_titles) == len(gold_titles))
    any_covered  = int(len(hit_titles) > 0)

    # Rank of first and last gold doc retrieved
    gold_ranks = [retrieved_ranks[t] for t in hit_titles if t in retrieved_ranks]
    first_gold_rank = min(gold_ranks) if gold_ranks else k + 1
    last_gold_rank  = max(gold_ranks) if gold_ranks else k + 1

    return {
        "gold_recall":    round(gold_recall, 4),
        "all_covered":    all_covered,
        "any_covered":    any_covered,
        "n_gold":         len(gold_titles),
        "n_retrieved_gold": len(hit_titles),
        "first_gold_rank":  first_gold_rank,
        "last_gold_rank":   last_gold_rank,
        "hit_titles":     list(hit_titles),
        "missed_titles":  list(gold_titles - hit_titles),
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=2000)
    p.add_argument("--per-stratum", type=int, default=100)
    p.add_argument("--min-stratum", type=int, default=20)
    p.add_argument("--top-k-list", type=int, nargs="+", default=[3, 5, 10, 20])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--encoder-type", default="openai", choices=["local", "openai"])
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--embedding-model", default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url", default="https://api.openai.com/v1")
    p.add_argument("--out", default="results/exp_retrieval_coverage")
    return p.parse_args()


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args()
    set_seed(args.seed)

    import spacy
    log.info("Loading spaCy...")
    nlp = spacy.load("en_core_web_sm")

    encoder_cfg = EncoderConfig(
        text_model=args.text_model,
        encoder_type=args.encoder_type,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
        embedding_model=args.embedding_model,
    )
    # Dummy LLM config — no generation in this experiment
    llm_cfg = LLMConfig(backend="openai_compat", model_id="gpt-4o-mini",
                        base_url="https://api.openai.com/v1",
                        api_key_env=args.embedding_api_key_env)

    log.info("Building retriever...")
    bundle = build_pipeline(encoder_cfg, CacheConfig(max_capacity=0), llm_cfg)
    retriever  = bundle.retriever
    text_enc   = bundle.text_enc

    # ── Load & annotate ──────────────────────────────────────────────────────
    log.info("Loading HotpotQA (limit=%d)...", args.limit)
    loader   = build_loader("hotpotqa")
    all_exs  = take(loader(limit=args.limit), args.limit)

    log.info("Annotating constraint dimensions...")
    annotated: list[tuple[QAExample, str]] = []
    for ex in all_exs:
        # Skip examples without gold doc annotations
        if not ex.gold_doc_ids:
            continue
        dims = label_constraints(ex.question, nlp)
        sl   = stratum_label(dims)
        annotated.append((ex, sl))

    strata: dict[str, list[QAExample]] = defaultdict(list)
    for ex, sl in annotated:
        strata[sl].append(ex)

    log.info("Stratum sizes (with gold docs):")
    for sl in STRATA_ORDER:
        log.info("  %-24s %d", sl, len(strata.get(sl, [])))

    # Sample per stratum (same RNG seed as exp_motivation for comparability)
    rng = np.random.default_rng(args.seed)
    selected: list[tuple[QAExample, str]] = []
    for sl in STRATA_ORDER:
        pool = strata.get(sl, [])
        if len(pool) < args.min_stratum:
            continue
        n_take = min(len(pool), args.per_stratum)
        idx = rng.choice(len(pool), n_take, replace=False)
        for i in idx:
            selected.append((pool[i], sl))

    log.info("Total examples selected: %d", len(selected))

    # ── Seed ContentDB ───────────────────────────────────────────────────────
    log.info("Seeding ContentDB with all contexts...")
    seed_db_from_examples(bundle.db, text_enc, [ex for ex, _ in selected])
    log.info("ContentDB: %d docs total", len(bundle.db._docs))

    # ── Run coverage analysis ─────────────────────────────────────────────────
    rows: list[dict] = []
    max_k = max(args.top_k_list)

    for i, (ex, sl) in enumerate(selected):
        # Retrieve once at max_k, then sub-select for smaller k values
        hits = retriever.retrieve_with_seed(ex.question, seed_ids=[], top_k=max_k)
        retrieved_titles_ordered = [passage_title(d.text) for d, _ in hits]
        gold_titles = set(ex.gold_doc_ids)

        # Annotate each gold doc with its constraint dimensions
        gold_dim_map: dict[str, FrozenSet[str]] = {}
        for j, ctx in enumerate(ex.contexts):
            t = passage_title(ctx)
            if t in gold_titles:
                gold_dim_map[t] = annotate_doc_dims(ctx, nlp)

        row: dict = {
            "idx":      i,
            "qid":      ex.qid,
            "question": ex.question,
            "stratum":  sl,
            "n_dims":   N_DIMS.get(sl, 0),
            "gold_titles": list(gold_titles),
            "n_gold":   len(gold_titles),
        }

        for k in args.top_k_list:
            top_k_titles = set(retrieved_titles_ordered[:k])
            hit   = top_k_titles & gold_titles
            n_g   = max(1, len(gold_titles))
            recall = len(hit) / n_g

            # Rank of first gold doc in the ordered list
            first_rank = next(
                (r + 1 for r, t in enumerate(retrieved_titles_ordered) if t in gold_titles),
                max_k + 1,
            )

            row[f"gold_recall@{k}"]   = round(recall, 4)
            row[f"all_covered@{k}"]   = int(len(hit) == len(gold_titles))
            row[f"any_covered@{k}"]   = int(len(hit) > 0)
            row[f"n_hit@{k}"]         = len(hit)
            row[f"first_gold_rank@{k}"] = first_rank

        # Per-dim missed analysis (at top-5)
        k_focus = 5
        top5_titles = set(retrieved_titles_ordered[:k_focus])
        missed_titles = gold_titles - top5_titles
        missed_dims: set[str] = set()
        for t in missed_titles:
            missed_dims |= set(gold_dim_map.get(t, set()))

        row["missed_gold_dims@5"] = sorted(missed_dims)

        rows.append(row)

        if (i + 1) % 50 == 0:
            log.info("[%d/%d] stratum=%s", i + 1, len(selected), sl)

    # ── Summary ───────────────────────────────────────────────────────────────
    def agg(subset: list[dict], k: int) -> dict:
        if not subset:
            return {}
        n = len(subset)
        return {
            "n":                n,
            f"gold_recall@{k}": round(sum(r[f"gold_recall@{k}"] for r in subset) / n, 4),
            f"all_covered@{k}": round(sum(r[f"all_covered@{k}"] for r in subset) / n, 4),
            f"any_covered@{k}": round(sum(r[f"any_covered@{k}"] for r in subset) / n, 4),
        }

    stratum_summary: dict = {}
    for sl in STRATA_ORDER:
        sl_rows = [r for r in rows if r["stratum"] == sl]
        if not sl_rows:
            continue
        entry: dict = {"n_dims": N_DIMS.get(sl, 0)}
        for k in args.top_k_list:
            entry.update(agg(sl_rows, k))
        stratum_summary[sl] = entry

    ndim_summary: dict = {}
    for nd in [1, 2, 3, 4]:
        nd_rows = [r for r in rows if r["n_dims"] == nd]
        if not nd_rows:
            continue
        entry = {}
        for k in args.top_k_list:
            entry.update(agg(nd_rows, k))
        ndim_summary[nd] = entry

    # Missed dimension analysis at top-5
    dim_miss: dict[str, int] = defaultdict(int)
    dim_total: dict[str, int] = defaultdict(int)
    for r in rows:
        for d in ["TIME", "ENTITY", "NUMERIC", "GEO"]:
            if d in r["stratum"] or r["stratum"].endswith("_only") and d in r["stratum"]:
                dim_total[d] += 1
                if d in r["missed_gold_dims@5"]:
                    dim_miss[d] += 1

    summary = {
        "n_total":       len(rows),
        "top_k_list":    args.top_k_list,
        "stratum_summary": stratum_summary,
        "ndim_summary":  {str(k): v for k, v in ndim_summary.items()},
        "config":        vars(args),
    }

    out_dir = ensure_dir(Path(args.out))
    write_jsonl(out_dir / "per_query.jsonl", rows)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ── Print report ──────────────────────────────────────────────────────────
    print(f"\n{'='*90}")
    print(f"PlainRAG Retrieval Coverage Analysis  |  {len(rows)} queries  |  HotpotQA")
    print(f"{'='*90}")

    # Per-stratum table (top-5 gold recall + all_covered)
    header = f"{'stratum':<22} {'n':>5}"
    for k in args.top_k_list:
        header += f"  {'recall@'+str(k):>10}  {'all@'+str(k):>6}"
    print(f"\n{header}")
    print("-" * len(header))
    for sl in STRATA_ORDER:
        if sl not in stratum_summary:
            continue
        s = stratum_summary[sl]
        line = f"{sl:<22} {s['n']:>5}"
        for k in args.top_k_list:
            line += f"  {s[f'gold_recall@{k}']:>10.3f}  {s[f'all_covered@{k}']:>6.3f}"
        print(line)

    # n_dims grouped
    print(f"\n--- Grouped by n_dims (gold_recall and all_covered) ---")
    header2 = f"{'n_dims':<8} {'n':>5}"
    for k in args.top_k_list:
        header2 += f"  {'recall@'+str(k):>10}  {'all@'+str(k):>6}"
    print(header2)
    print("-" * len(header2))
    for nd in [1, 2, 3, 4]:
        g = ndim_summary.get(nd)
        if not g:
            continue
        line = f"{nd:<8} {g['n']:>5}"
        for k in args.top_k_list:
            line += f"  {g[f'gold_recall@{k}']:>10.3f}  {g[f'all_covered@{k}']:>6.3f}"
        print(line)

    # Missed dimension breakdown
    print(f"\n--- Which constraint dimension's gold docs are most often missed (top-5) ---")
    for d in ["TIME", "ENTITY", "NUMERIC", "GEO"]:
        missed_rows = [r for r in rows if d in r["missed_gold_dims@5"]]
        relevant_rows = [r for r in rows if d in (r["stratum"] + "_")]  # rough match
        print(f"  {d:<10}: {len(missed_rows):>4} queries have a {d}-relevant gold doc missed "
              f"(out of {len(relevant_rows)} {d}-constrained queries)")

    log.info("Results written to %s", out_dir)


if __name__ == "__main__":
    main()
