"""Experiment: RAPTOR vs PlainRAG vs TypedSubmodular retrieval coverage on HotpotQA.

Compares three retrieval methods on gold_recall@K (fraction of gold supporting
documents retrieved in top-K) and all_covered@K (all gold docs retrieved).

All three methods operate over the **same pooled document corpus** built from
all selected examples' contexts merged together — the setting most favourable
to RAPTOR (its intended global-corpus use case).

Methods:
  PlainRAG         – dense cosine (SkylineRetriever.retrieve_with_seed)
  TypedSubmodular  – Phase 1 typed pool + Phase 2 greedy Δf + Phase 3 D_miss
  RAPTOR           – recursive abstractive tree (collapse_tree=True)

Sub-goals for MOSAIC are extracted via spaCy NER (no LLM calls), identical
to exp_typed_submodular.py so results are directly comparable.

Usage:
    python -m experiments.exp_raptor_comparison \\
        --limit 2000 --per-stratum 50 \\
        --top-k-list 3 5 10 20 \\
        --sum-backend openai_compat \\
        --sum-model gpt-4.1-nano \\
        --sum-base-url https://api.openai.com/v1 \\
        --encoder-type openai --embedding-model text-embedding-3-small \\
        --out results/exp_raptor_comparison
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.retrieval.typed_submodular import TypedSubmodularRetriever
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from data_pipeline.common import build_loader, take
from experiments.common import build_pipeline, seed_db_from_examples
from deprecated.experiments.exp_motivation import STRATA_ORDER, N_DIMS, label_constraints, stratum_label
from deprecated.experiments.exp_typed_submodular import (
    question_to_subgoals,
    encode_subgoals,
    passage_title,
)
from experiments.raptor_adapter import build_raptor_retriever, RaptorRetriever

log = logging.getLogger("exp_raptor_comparison")


# ── Gold-recall helpers ───────────────────────────────────────────────────────

def raptor_gold_recall(nodes, gold_titles: set, k: int) -> tuple[float, int]:
    """Compute (recall, all_covered) for RAPTOR's retrieved nodes.

    A gold title is considered 'hit' when it appears as a prefix in any
    retrieved node's text (matching the "Title: body..." format of HotpotQA).
    Summary nodes may also contain a title as a substring — we accept both.
    """
    retrieved = set()
    for node in nodes[:k]:
        txt = node.text
        # Try exact prefix match first (leaf nodes: "Title: ...")
        pt = passage_title(txt)
        if pt in gold_titles:
            retrieved.add(pt)
        # Fallback: substring match (summary nodes may mention titles inline)
        for gt in gold_titles:
            if gt.lower() in txt.lower():
                retrieved.add(gt)
    n_g = max(1, len(gold_titles))
    recall = round(len(retrieved & gold_titles) / n_g, 4)
    covered = int(len(retrieved & gold_titles) == len(gold_titles))
    return recall, covered


# ── Per-example evaluation ────────────────────────────────────────────────────

def run_single(
    ex,
    plain_retriever,
    typed_retriever: TypedSubmodularRetriever,
    raptor_retriever,
    text_enc,
    text_dim: int,
    nlp,
    top_k_list: list[int],
) -> dict:
    max_k = max(top_k_list)
    gold_titles = set(ex.gold_doc_ids)

    # ── PlainRAG ────────────────────────────────────────────────────────────
    plain_hits = plain_retriever.retrieve_with_seed(ex.question, seed_ids=[], top_k=max_k)
    plain_titles = [passage_title(d.text) for d, _ in plain_hits]

    # ── MOSAIC sub-goals ────────────────────────────────────────────────────
    q_emb = np.asarray(text_enc.encode([ex.question])[0], dtype=np.float32)
    sub_goals = question_to_subgoals(ex.question, nlp)
    sg_embs = encode_subgoals(sub_goals, text_enc, text_dim)

    # ── TypedSubmodular ─────────────────────────────────────────────────────
    typed_hits = typed_retriever.retrieve_submodular(
        sub_goals=sub_goals,
        sg_embeddings=sg_embs,
        query_emb=q_emb,
        budget=max_k,
    )
    typed_titles = [passage_title(d.text) for d, _ in typed_hits]

    # ── RAPTOR ──────────────────────────────────────────────────────────────
    raptor_nodes = raptor_retriever.retrieve(ex.question, top_k=max_k)

    row: dict = {
        "qid": ex.qid,
        "question": ex.question,
        "gold_titles": list(gold_titles),
        "n_gold": len(gold_titles),
        "n_subgoals": len(sub_goals),
    }

    for k in top_k_list:
        plain_k  = set(plain_titles[:k])
        typed_k  = set(typed_titles[:k])
        n_g = max(1, len(gold_titles))

        raptor_rec, raptor_all = raptor_gold_recall(raptor_nodes, gold_titles, k)

        row[f"plain_recall@{k}"]   = round(len(plain_k & gold_titles) / n_g, 4)
        row[f"typed_recall@{k}"]   = round(len(typed_k & gold_titles) / n_g, 4)
        row[f"raptor_recall@{k}"]  = raptor_rec
        row[f"plain_all@{k}"]      = int(len(plain_k  & gold_titles) == len(gold_titles))
        row[f"typed_all@{k}"]      = int(len(typed_k  & gold_titles) == len(gold_titles))
        row[f"raptor_all@{k}"]     = raptor_all

    return row


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--limit",        type=int, default=2000)
    p.add_argument("--per-stratum",  type=int, default=50)
    p.add_argument("--min-stratum",  type=int, default=20)
    p.add_argument("--top-k-list",   type=int, nargs="+", default=[3, 5, 10, 20])
    p.add_argument("--seed",         type=int, default=42)
    # Encoder (shared by all three methods)
    p.add_argument("--encoder-type",          default="openai", choices=["local", "openai"])
    p.add_argument("--text-model",            default="BAAI/bge-base-en-v1.5")
    p.add_argument("--embedding-model",       default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url",    default="https://api.openai.com/v1")
    # LLM for RAPTOR summarisation only
    p.add_argument("--sum-backend",       default="openai_compat")
    p.add_argument("--sum-model",         default="gpt-4.1-nano")
    p.add_argument("--sum-base-url",      default="https://api.openai.com/v1")
    p.add_argument("--sum-api-key-env",   default="OPENAI_API_KEY")
    # TypedSubmodular hyperparams
    p.add_argument("--phase1-per-dim",      type=int,   default=20)
    p.add_argument("--plain-pool-n",        type=int,   default=30)
    p.add_argument("--coverage-threshold",  type=float, default=0.6)
    # RAPTOR hyperparams
    p.add_argument("--raptor-layers",       type=int,   default=5)
    p.add_argument("--raptor-chunk-tokens", type=int,   default=100)
    p.add_argument("--raptor-sum-length",   type=int,   default=100)
    # RAPTOR tree cache: skip rebuild if path already exists
    p.add_argument("--raptor-cache",        default=None,
                   help="Path to pickle file for RAPTOR tree. If exists, load it; "
                        "otherwise build the tree and save here.")
    # Output
    p.add_argument("--out", default="results/exp_raptor_comparison")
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
    sum_llm_cfg = LLMConfig(
        backend=args.sum_backend,
        model_id=args.sum_model,
        base_url=args.sum_base_url,
        api_key_env=args.sum_api_key_env,
    )

    log.info("Building pipeline (enrich_docs=True)...")
    bundle = build_pipeline(
        encoder_cfg,
        CacheConfig(max_capacity=0),
        sum_llm_cfg,
        enrich_docs=True,
    )
    text_enc = bundle.text_enc
    plain_retriever = bundle.retriever

    if hasattr(text_enc, "dim"):
        text_dim = int(text_enc.dim)
    else:
        text_dim = encoder_cfg.text_dim

    typed_retriever = TypedSubmodularRetriever(
        db=bundle.db,
        encoder=text_enc,
        coverage_threshold=args.coverage_threshold,
        phase1_per_dim=args.phase1_per_dim,
        plain_pool_n=args.plain_pool_n,
    )

    # ── Load & stratify ──────────────────────────────────────────────────────
    log.info("Loading HotpotQA (limit=%d)...", args.limit)
    loader = build_loader("hotpotqa")
    all_exs = take(loader(limit=args.limit), args.limit)

    log.info("Annotating constraint dimensions...")
    strata: dict[str, list] = defaultdict(list)
    for ex in all_exs:
        if not ex.gold_doc_ids:
            continue
        dims = label_constraints(ex.question, nlp)
        sl = stratum_label(dims)
        strata[sl].append(ex)

    rng = np.random.default_rng(args.seed)
    selected: list[tuple] = []
    for sl in STRATA_ORDER:
        pool = strata.get(sl, [])
        if len(pool) < args.min_stratum:
            continue
        n_take = min(len(pool), args.per_stratum)
        idx = rng.choice(len(pool), n_take, replace=False)
        for i in idx:
            selected.append((pool[i], sl))

    log.info("Total examples selected: %d", len(selected))

    # ── Build global pooled corpus (all selected examples' contexts) ─────────
    log.info("Pooling contexts from %d examples into global corpus...", len(selected))
    seen_texts: set[str] = set()
    all_passages: list[str] = []
    for ex, _ in selected:
        for ctx in ex.contexts:
            txt = ctx if isinstance(ctx, str) else str(ctx)
            if txt not in seen_texts:
                all_passages.append(txt)
                seen_texts.add(txt)

    log.info("Global corpus: %d unique passages", len(all_passages))

    # ── Seed ContentDB with pooled corpus (PlainRAG + MOSAIC) ────────────────
    log.info("Seeding ContentDB (DocEnricher active)...")
    seed_db_from_examples(
        bundle.db, text_enc,
        [ex for ex, _ in selected],
        enricher=bundle.enricher,
    )
    log.info("ContentDB: %d docs", len(bundle.db._docs))

    # ── Build (or load) RAPTOR tree ───────────────────────────────────────────
    cache_path = Path(args.raptor_cache) if args.raptor_cache else None
    if cache_path and cache_path.exists():
        log.info("Loading RAPTOR tree from cache: %s", cache_path)
        raptor_retriever = RaptorRetriever.load(cache_path, text_enc)
    else:
        log.info("Building RAPTOR tree (%d passages, model=%s)...",
                 len(all_passages), args.sum_model)
        raptor_retriever = build_raptor_retriever(
            passages=all_passages,
            text_enc=text_enc,
            llm_cfg=sum_llm_cfg,
            num_layers=args.raptor_layers,
            max_chunk_tokens=args.raptor_chunk_tokens,
            summarization_length=args.raptor_sum_length,
        )
        if cache_path:
            ensure_dir(cache_path.parent)
            raptor_retriever.save(cache_path)

    # ── Run evaluation ────────────────────────────────────────────────────────
    rows: list[dict] = []
    for i, (ex, sl) in enumerate(selected):
        row = run_single(
            ex, plain_retriever, typed_retriever, raptor_retriever,
            text_enc, text_dim, nlp, args.top_k_list,
        )
        row["stratum"] = sl
        row["n_dims"] = N_DIMS.get(sl, 0)
        rows.append(row)

        if (i + 1) % 50 == 0:
            log.info("[%d/%d] stratum=%s", i + 1, len(selected), sl)

    # ── Aggregate ─────────────────────────────────────────────────────────────
    def agg(subset: list[dict], k: int) -> dict:
        if not subset:
            return {}
        n = len(subset)
        return {
            "n": n,
            f"plain_recall@{k}":  round(sum(r[f"plain_recall@{k}"]  for r in subset) / n, 4),
            f"typed_recall@{k}":  round(sum(r[f"typed_recall@{k}"]  for r in subset) / n, 4),
            f"raptor_recall@{k}": round(sum(r[f"raptor_recall@{k}"] for r in subset) / n, 4),
            f"plain_all@{k}":     round(sum(r[f"plain_all@{k}"]     for r in subset) / n, 4),
            f"typed_all@{k}":     round(sum(r[f"typed_all@{k}"]     for r in subset) / n, 4),
            f"raptor_all@{k}":    round(sum(r[f"raptor_all@{k}"]    for r in subset) / n, 4),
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

    summary = {
        "n_total": len(rows),
        "top_k_list": args.top_k_list,
        "n_passages_global": len(all_passages),
        "raptor_tree_nodes": len(raptor_retriever._ra.tree.all_nodes),
        "raptor_tree_layers": raptor_retriever._ra.tree.num_layers,
        "stratum_summary": stratum_summary,
        "ndim_summary": {str(k): v for k, v in ndim_summary.items()},
        "config": vars(args),
    }

    out_dir = ensure_dir(Path(args.out))
    write_jsonl(out_dir / "per_query.jsonl", rows)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ── Print comparison table ─────────────────────────────────────────────────
    print(f"\n{'='*120}")
    print(f"RAPTOR vs TypedSubmodular vs PlainRAG  |  {len(rows)} queries  |  HotpotQA")
    print(f"Global corpus: {len(all_passages)} passages  |  "
          f"RAPTOR tree: {summary['raptor_tree_nodes']} nodes, {summary['raptor_tree_layers']} layers")
    print(f"{'='*120}")

    for k_focus in args.top_k_list:
        print(f"\n--- gold_recall@{k_focus} ---")
        header = (f"{'stratum':<24} {'n':>5}"
                  f"  {'plain':>8}  {'raptor':>8}  {'submod':>8}"
                  f"  {'Δraptor':>8}  {'Δsubmod':>8}"
                  f"  {'pl_all':>7}  {'ra_all':>7}  {'sm_all':>7}")
        print(header)
        print("-" * len(header))
        for sl in STRATA_ORDER:
            if sl not in stratum_summary:
                continue
            s = stratum_summary[sl]
            pr = s[f"plain_recall@{k_focus}"]
            rr = s[f"raptor_recall@{k_focus}"]
            tr = s[f"typed_recall@{k_focus}"]
            pa = s[f"plain_all@{k_focus}"]
            ra = s[f"raptor_all@{k_focus}"]
            ta = s[f"typed_all@{k_focus}"]
            print(
                f"{sl:<24} {s['n']:>5}"
                f"  {pr:>8.3f}  {rr:>8.3f}  {tr:>8.3f}"
                f"  {rr-pr:>+8.3f}  {tr-pr:>+8.3f}"
                f"  {pa:>7.3f}  {ra:>7.3f}  {ta:>7.3f}"
            )

    print(f"\n--- Grouped by n_dims ---")
    for k_focus in args.top_k_list:
        print(f"\n  @{k_focus}:")
        for nd in [1, 2, 3, 4]:
            g = ndim_summary.get(nd)
            if not g:
                continue
            pr = g[f"plain_recall@{k_focus}"]
            rr = g[f"raptor_recall@{k_focus}"]
            tr = g[f"typed_recall@{k_focus}"]
            print(
                f"    n_dims={nd}  n={g['n']}  "
                f"plain={pr:.3f}  raptor={rr:.3f}({rr-pr:+.3f})  "
                f"submod={tr:.3f}({tr-pr:>+.3f})"
            )

    log.info("Results written to %s", out_dir)


if __name__ == "__main__":
    main()
