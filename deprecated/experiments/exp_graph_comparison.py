"""Experiment: PlainRAG vs TypedSubmodular vs RAPTOR vs HippoRAG v2 vs LightRAG vs GraphRAG.

Compares six retrieval methods on gold_recall@K (fraction of gold supporting
documents retrieved in top-K) and all_covered@K (all gold docs retrieved).

All methods operate over the **same pooled document corpus** built from all
selected examples' contexts merged together.

Methods:
  PlainRAG         – dense cosine (SkylineRetriever.retrieve_with_seed)
  TypedSubmodular  – Phase 1 typed pool + Phase 2 greedy Δf + Phase 3 D_miss
  RAPTOR           – recursive abstractive tree (collapse_tree=True)
  HippoRAG         – OpenIE KG + PPR retrieval (HippoRAG v2)
  LightRAG         – entity/relation KG + hybrid (local+global) retrieval
  GraphRAG         – community KG + local_search (entity-guided text-unit retrieval)

Sub-goals for TypedSubmodular are extracted via spaCy NER (no LLM calls).

NOTE on embedding fairness:
  PlainRAG, TypedSubmodular, RAPTOR, HippoRAG all use BAAI/bge-base-en-v1.5.
  LightRAG uses the same encoder via a custom async wrapper.
  GraphRAG uses text-embedding-3-small (its LiteLLM pipeline cannot accept a
  custom Python encoder); this is documented as a caveat in the results.

Usage:
    python -m experiments.exp_graph_comparison \\
        --limit 2000 --per-stratum 50 \\
        --top-k-list 3 5 10 20 \\
        --llm-backend openai_compat \\
        --llm-model gpt-4.1-nano \\
        --llm-base-url https://api.openai.com/v1 \\
        --encoder-type openai --embedding-model text-embedding-3-small \\
        --methods plain typed raptor hipporag lightrag graphrag \\
        --out results/exp_graph_comparison
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import List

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

log = logging.getLogger("exp_graph_comparison")

ALL_METHODS = ["plain", "typed", "raptor", "hipporag", "lightrag", "graphrag"]


# ── Gold-recall helpers ───────────────────────────────────────────────────────

def recall_from_texts(retrieved_texts: List[str], gold_titles: set, k: int) -> tuple[float, int]:
    """Gold recall + all_covered from a ranked list of passage texts."""
    retrieved = set()
    for txt in retrieved_texts[:k]:
        pt = passage_title(txt)
        if pt in gold_titles:
            retrieved.add(pt)
        for gt in gold_titles:
            if gt.lower() in txt.lower():
                retrieved.add(gt)
    n_g = max(1, len(gold_titles))
    rec = round(len(retrieved & gold_titles) / n_g, 4)
    all_cov = int(len(retrieved & gold_titles) == len(gold_titles))
    return rec, all_cov


def raptor_recall(nodes, gold_titles: set, k: int) -> tuple[float, int]:
    """Gold recall for RAPTOR Node objects (has .text attribute)."""
    return recall_from_texts([n.text for n in nodes[:k]], gold_titles, k)


# ── Per-example evaluation ────────────────────────────────────────────────────

def run_single(
    ex,
    methods: set[str],
    plain_retriever,
    typed_retriever: TypedSubmodularRetriever,
    raptor_retriever,
    hipporag_retriever,
    lightrag_retriever,
    graphrag_retriever,
    text_enc,
    text_dim: int,
    nlp,
    top_k_list: List[int],
) -> dict:
    max_k = max(top_k_list)
    gold_titles = set(ex.gold_doc_ids)

    row: dict = {
        "qid": ex.qid,
        "question": ex.question,
        "gold_titles": list(gold_titles),
        "n_gold": len(gold_titles),
    }

    # ── PlainRAG ─────────────────────────────────────────────────────────────
    plain_texts: List[str] = []
    if "plain" in methods or "typed" in methods:
        plain_hits = plain_retriever.retrieve_with_seed(ex.question, seed_ids=[], top_k=max_k)
        plain_texts = [d.text for d, _ in plain_hits]

    # ── Sub-goals (shared by TypedSubmodular) ─────────────────────────────────
    sub_goals = question_to_subgoals(ex.question, nlp) if "typed" in methods else []
    if "typed" in methods:
        q_emb = np.asarray(text_enc.encode([ex.question])[0], dtype=np.float32)
        sg_embs = encode_subgoals(sub_goals, text_enc, text_dim) if sub_goals else {}
    else:
        q_emb = None
        sg_embs = {}
    row["n_subgoals"] = len(sub_goals)

    # ── TypedSubmodular ───────────────────────────────────────────────────────
    typed_texts: List[str] = []
    if "typed" in methods:
        typed_hits = typed_retriever.retrieve_submodular(
            sub_goals=sub_goals, sg_embeddings=sg_embs,
            query_emb=q_emb, budget=max_k,  # q_emb is always set when "typed" in methods
        )
        typed_texts = [d.text for d, _ in typed_hits]

    # ── RAPTOR ────────────────────────────────────────────────────────────────
    raptor_nodes = []
    if "raptor" in methods:
        raptor_nodes = raptor_retriever.retrieve(ex.question, top_k=max_k)

    # ── HippoRAG ─────────────────────────────────────────────────────────────
    hipporag_texts: List[str] = []
    if "hipporag" in methods:
        hipporag_texts = hipporag_retriever.retrieve(ex.question, top_k=max_k)

    # ── LightRAG ─────────────────────────────────────────────────────────────
    lightrag_texts: List[str] = []
    if "lightrag" in methods:
        lightrag_texts = lightrag_retriever.retrieve(ex.question, top_k=max_k)

    # ── GraphRAG ─────────────────────────────────────────────────────────────
    graphrag_texts: List[str] = []
    if "graphrag" in methods:
        graphrag_texts = graphrag_retriever.retrieve(ex.question, top_k=max_k)

    # ── Metrics per k ─────────────────────────────────────────────────────────
    for k in top_k_list:
        n_g = max(1, len(gold_titles))

        if "plain" in methods:
            plain_k = set(passage_title(t) for t in plain_texts[:k])
            row[f"plain_recall@{k}"] = round(len(plain_k & gold_titles) / n_g, 4)
            row[f"plain_all@{k}"]    = int(plain_k >= gold_titles)

        if "typed" in methods:
            typed_k = set(passage_title(t) for t in typed_texts[:k])
            row[f"typed_recall@{k}"] = round(len(typed_k & gold_titles) / n_g, 4)
            row[f"typed_all@{k}"]    = int(typed_k >= gold_titles)

        if "raptor" in methods:
            rr, ra = raptor_recall(raptor_nodes, gold_titles, k)
            row[f"raptor_recall@{k}"] = rr
            row[f"raptor_all@{k}"]    = ra

        if "hipporag" in methods:
            hr, ha = recall_from_texts(hipporag_texts, gold_titles, k)
            row[f"hipporag_recall@{k}"] = hr
            row[f"hipporag_all@{k}"]    = ha

        if "lightrag" in methods:
            lr, la = recall_from_texts(lightrag_texts, gold_titles, k)
            row[f"lightrag_recall@{k}"] = lr
            row[f"lightrag_all@{k}"]    = la

        if "graphrag" in methods:
            gr, ga = recall_from_texts(graphrag_texts, gold_titles, k)
            row[f"graphrag_recall@{k}"] = gr
            row[f"graphrag_all@{k}"]    = ga

    return row


# ── Aggregation ───────────────────────────────────────────────────────────────

def agg(subset: List[dict], k: int, methods: set[str]) -> dict:
    if not subset:
        return {}
    n = len(subset)
    out: dict = {"n": n}
    for m in methods:
        if f"{m}_recall@{k}" in subset[0]:
            out[f"{m}_recall@{k}"] = round(
                sum(r[f"{m}_recall@{k}"] for r in subset) / n, 4
            )
            out[f"{m}_all@{k}"] = round(
                sum(r[f"{m}_all@{k}"] for r in subset) / n, 4
            )
    return out


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--limit",        type=int, default=2000)
    p.add_argument("--per-stratum",  type=int, default=50)
    p.add_argument("--min-stratum",  type=int, default=20)
    p.add_argument("--top-k-list",   type=int, nargs="+", default=[3, 5, 10, 20])
    p.add_argument("--seed",         type=int, default=42)
    p.add_argument("--methods",      nargs="+", default=ALL_METHODS,
                   choices=ALL_METHODS,
                   help="Which methods to run (default: all)")
    # Encoder (shared by plain/typed/raptor/hipporag/lightrag)
    p.add_argument("--encoder-type",          default="openai", choices=["local", "openai"])
    p.add_argument("--text-model",            default="BAAI/bge-base-en-v1.5")
    p.add_argument("--embedding-model",       default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url",    default="https://api.openai.com/v1")
    # LLM (shared by raptor/hipporag/lightrag/graphrag; not used by plain/typed)
    p.add_argument("--llm-backend",       default="openai_compat")
    p.add_argument("--llm-model",         default="gpt-4.1-nano")
    p.add_argument("--llm-base-url",      default="https://api.openai.com/v1")
    p.add_argument("--llm-api-key-env",   default="OPENAI_API_KEY")
    # GraphRAG-specific embedding (can't use local BGE — see module docstring)
    p.add_argument("--graphrag-embedding-model",   default="text-embedding-3-large")
    p.add_argument("--graphrag-embedding-key-env", default="OPENAI_API_KEY")
    p.add_argument("--graphrag-embedding-url",     default="https://api.openai.com/v1")
    # TypedSubmodular hyperparams
    p.add_argument("--phase1-per-dim",      type=int,   default=20)
    p.add_argument("--plain-pool-n",        type=int,   default=30)
    p.add_argument("--coverage-threshold",  type=float, default=0.6)
    # RAPTOR hyperparams
    p.add_argument("--raptor-layers",       type=int, default=5)
    p.add_argument("--raptor-chunk-tokens", type=int, default=100)
    p.add_argument("--raptor-sum-length",   type=int, default=100)
    p.add_argument("--raptor-cache",        default=None)
    # HippoRAG hyperparams
    p.add_argument("--hipporag-save-dir",   default=None,
                   help="Path for HippoRAG KG artefacts; auto-created if not set.")
    # LightRAG hyperparams
    p.add_argument("--lightrag-working-dir", default=None,
                   help="Path for LightRAG KG artefacts; auto-created if not set.")
    # GraphRAG hyperparams
    p.add_argument("--graphrag-output-dir", default=None,
                   help="Path for GraphRAG Parquet artefacts; auto-created if not set.")
    # Output
    p.add_argument("--out", default="results/exp_graph_comparison")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args()
    set_seed(args.seed)
    methods = set(args.methods)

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
    llm_cfg = LLMConfig(
        backend=args.llm_backend,
        model_id=args.llm_model,
        base_url=args.llm_base_url,
        api_key_env=args.llm_api_key_env,
    )

    log.info("Building pipeline (enrich_docs=True)...")
    bundle = build_pipeline(
        encoder_cfg,
        CacheConfig(max_capacity=0),
        llm_cfg,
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
    ) if "typed" in methods else None

    # ── Load & stratify ───────────────────────────────────────────────────────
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

    # ── Pool corpus ───────────────────────────────────────────────────────────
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

    # ── Seed ContentDB (PlainRAG + MOSAIC) ────────────────────────────────────
    log.info("Seeding ContentDB...")
    seed_db_from_examples(
        bundle.db, text_enc,
        [ex for ex, _ in selected],
        enricher=bundle.enricher,
    )
    log.info("ContentDB: %d docs", len(bundle.db._docs))

    # ── Build RAPTOR tree ─────────────────────────────────────────────────────
    raptor_retriever = None
    if "raptor" in methods:
        cache_path = Path(args.raptor_cache) if args.raptor_cache else None
        if cache_path and cache_path.exists():
            log.info("Loading RAPTOR tree from cache: %s", cache_path)
            raptor_retriever = RaptorRetriever.load(cache_path, text_enc)
        else:
            log.info("Building RAPTOR tree (%d passages)...", len(all_passages))
            raptor_retriever = build_raptor_retriever(
                passages=all_passages, text_enc=text_enc, llm_cfg=llm_cfg,
                num_layers=args.raptor_layers,
                max_chunk_tokens=args.raptor_chunk_tokens,
                summarization_length=args.raptor_sum_length,
            )
            if cache_path:
                ensure_dir(cache_path.parent)
                raptor_retriever.save(cache_path)

    # ── Build HippoRAG index ──────────────────────────────────────────────────
    hipporag_retriever = None
    if "hipporag" in methods:
        from experiments.hipporag_adapter import build_hipporag_retriever
        log.info("Building HippoRAG index...")
        # HippoRAG selects its embedding backend by prefix:
        #   "Transformers/<model>"  → HuggingFace Transformers (local)
        #   "text-embedding-*"      → OpenAI API
        # We always want the same local BGE model as PlainRAG/MOSAIC.
        hippo_emb = (
            f"Transformers/{args.text_model}"
            if args.encoder_type == "local"
            else "text-embedding-3-small"
        )
        hipporag_retriever = build_hipporag_retriever(
            passages=all_passages,
            llm_cfg=llm_cfg,
            embedding_model_name=hippo_emb,
            save_dir=args.hipporag_save_dir,
        )

    # ── Build LightRAG KG ────────────────────────────────────────────────────
    lightrag_retriever = None
    if "lightrag" in methods:
        from experiments.lightrag_adapter import build_lightrag_retriever
        log.info("Building LightRAG KG...")
        lightrag_retriever = build_lightrag_retriever(
            passages=all_passages,
            text_enc=text_enc,
            text_dim=text_dim,
            llm_cfg=llm_cfg,
            working_dir=args.lightrag_working_dir,
        )

    # ── Build GraphRAG index ──────────────────────────────────────────────────
    graphrag_retriever = None
    if "graphrag" in methods:
        from experiments.graphrag_adapter import build_graphrag_retriever
        log.info("Building GraphRAG index...")
        graphrag_retriever = build_graphrag_retriever(
            passages=all_passages,
            llm_cfg=llm_cfg,
            embedding_model=args.graphrag_embedding_model,
            embedding_api_key_env=args.graphrag_embedding_key_env,
            embedding_base_url=args.graphrag_embedding_url,
            output_dir=args.graphrag_output_dir,
        )

    # ── Run evaluation ────────────────────────────────────────────────────────
    rows: list[dict] = []
    for i, (ex, sl) in enumerate(selected):
        row = run_single(
            ex, methods,
            plain_retriever, typed_retriever,
            raptor_retriever, hipporag_retriever,
            lightrag_retriever, graphrag_retriever,
            text_enc, text_dim, nlp, args.top_k_list,
        )
        row["stratum"] = sl
        row["n_dims"] = N_DIMS.get(sl, 0)
        rows.append(row)
        if (i + 1) % 50 == 0:
            log.info("[%d/%d] stratum=%s", i + 1, len(selected), sl)

    # ── Aggregate ─────────────────────────────────────────────────────────────
    stratum_summary: dict = {}
    for sl in STRATA_ORDER:
        sl_rows = [r for r in rows if r["stratum"] == sl]
        if not sl_rows:
            continue
        entry: dict = {"n_dims": N_DIMS.get(sl, 0)}
        for k in args.top_k_list:
            entry.update(agg(sl_rows, k, methods))
        stratum_summary[sl] = entry

    ndim_summary: dict = {}
    for nd in [1, 2, 3, 4]:
        nd_rows = [r for r in rows if r["n_dims"] == nd]
        if not nd_rows:
            continue
        entry = {}
        for k in args.top_k_list:
            entry.update(agg(nd_rows, k, methods))
        ndim_summary[nd] = entry

    summary = {
        "n_total": len(rows),
        "top_k_list": args.top_k_list,
        "methods": list(methods),
        "n_passages_global": len(all_passages),
        "stratum_summary": stratum_summary,
        "ndim_summary": {str(k): v for k, v in ndim_summary.items()},
        "config": vars(args),
    }
    if raptor_retriever is not None:
        summary["raptor_tree_nodes"]  = len(raptor_retriever._ra.tree.all_nodes)
        summary["raptor_tree_layers"] = raptor_retriever._ra.tree.num_layers

    out_dir = ensure_dir(Path(args.out))
    write_jsonl(out_dir / "per_query.jsonl", rows)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ── Print comparison table ─────────────────────────────────────────────────
    active = [m for m in ALL_METHODS if m in methods]
    ref = "plain" if "plain" in methods else active[0]

    print(f"\n{'='*130}")
    print(f"Graph-method retrieval comparison  |  {len(rows)} queries  |  HotpotQA")
    print(f"Global corpus: {len(all_passages)} passages")
    print(f"{'='*130}")

    for k_focus in args.top_k_list:
        print(f"\n--- gold_recall@{k_focus} ---")
        method_cols = "  ".join(f"{m:>10}" for m in active)
        print(f"{'stratum':<24} {'n':>5}  {method_cols}")
        print("-" * (30 + 12 * len(active)))
        for sl in STRATA_ORDER:
            if sl not in stratum_summary:
                continue
            s = stratum_summary[sl]
            vals = "  ".join(
                f"{s[f'{m}_recall@{k_focus}']:>10.3f}"
                if f"{m}_recall@{k_focus}" in s else f"{'N/A':>10}"
                for m in active
            )
            print(f"{sl:<24} {s.get('n', 0):>5}  {vals}")

    print(f"\n--- Grouped by n_dims ---")
    for k_focus in args.top_k_list:
        print(f"\n  @{k_focus}:")
        ref_key = f"{ref}_recall@{k_focus}"
        for nd in [1, 2, 3, 4]:
            g = ndim_summary.get(nd)
            if not g:
                continue
            ref_val = g.get(ref_key, 0.0)
            parts = [f"n_dims={nd}  n={g.get('n', '?')}"]
            for m in active:
                v = g.get(f"{m}_recall@{k_focus}", None)
                if v is not None:
                    delta = f"({v-ref_val:+.3f})" if m != ref else ""
                    parts.append(f"{m}={v:.3f}{delta}")
            print("    " + "  ".join(parts))

    log.info("Results written to %s", out_dir)


if __name__ == "__main__":
    main()
