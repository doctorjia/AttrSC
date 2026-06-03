"""Experiment: Retrieval strategy comparison (no AttrHC QA cache).

Compares four retrieval strategies — every query always calls the LLM for
generation.  The comparison isolates the effect of retrieval strategy on
answer quality and latency.

Configs:
  cosine_full          — Pure cosine (dense) search over full ContentDB
  skyline_full         — Typed-phi SkylineRetriever over full ContentDB
  doc_skyline          — Typed-phi over DocumentSkylineCache (K docs) only
  doc_skyline_fallback — DocumentSkylineCache fast path; full ContentDB fills
                         remaining top-k slots not already covered by mini_db

Usage:
    python -m experiments.exp_retrieval_strategies \\
        --dataset hotpotqa --limit 500 \\
        --enrich --doc-skyline-k 2000 \\
        --backend openai_compat --model gpt-4.1-mini \\
        --encoder-type openai --embedding-model text-embedding-3-small \\
        --out results/exp_retrieval_strategies_hotpotqa
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from attrhc.config import EncoderConfig, LLMConfig
from attrhc.metrics import exact_match, f1_score
from attrhc.rag.prompts import GEN_SYSTEM, GEN_USER_TMPL
from attrhc.retrieval import DocumentSkylineCache, SkylineRetriever
from attrhc.retrieval.content_db import ContentDB, Document
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from data_pipeline.common import build_loader, take
from experiments.common import build_pipeline, seed_db_from_examples

log = logging.getLogger("exp_retrieval_strategies")

# ──────────────────────────────────────────────────────────────────────────────
# Config definitions
# ──────────────────────────────────────────────────────────────────────────────

CONFIGS: list[dict] = [
    dict(name="cosine_full",          cosine=True,  mini=False, fallback=False),
    dict(name="skyline_full",         cosine=False, mini=False, fallback=False),
    dict(name="doc_skyline",          cosine=False, mini=True,  fallback=False),
    dict(name="doc_skyline_fallback", cosine=False, mini=True,  fallback=True),
]


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Retrieval strategy comparison experiment")
    p.add_argument("--dataset", required=True,
                   choices=["hotpotqa", "timeqa", "loong", "popqa",
                            "natural_questions", "triviaqa", "pubmed_qa"])
    p.add_argument("--split", default=None)
    p.add_argument("--limit", type=int, default=500,
                   help="Number of examples to evaluate")
    p.add_argument("--top-k", type=int, default=8,
                   help="Maximum documents to retrieve per query")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="openai_compat")
    p.add_argument("--model", default="gpt-4.1-mini")
    p.add_argument("--decomp-backend", default=None)
    p.add_argument("--decomp-model", default=None)
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--encoder-type", default="openai", choices=["local", "openai"])
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--embedding-model", default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url", default="https://api.openai.com/v1")
    p.add_argument("--data-path", default=None)
    p.add_argument("--enrich", action="store_true",
                   help="Enable DocEnricher (entity/time/numeric/geo attribute fields)")
    p.add_argument("--doc-skyline-k", type=int, default=-1,
                   help="DocumentSkylineCache size K (0=skip, -1=auto data-driven termination, N>0=fixed K)")
    p.add_argument("--doc-skyline-min-diversity", type=float, default=0.05,
                   help="Auto mode: stop when next candidate cosine dist < this (default 0.05)")
    p.add_argument("--theta-tau", type=float, default=0.5,
                   help="Per-type phi threshold for SkylineRetriever coverage")
    p.add_argument("--theta-omega", type=float, default=0.7,
                   help="Semantic omega threshold for SkylineRetriever coverage")
    p.add_argument("--out", default="results/exp_retrieval_strategies")
    p.add_argument("--db-cache", default=None,
                   help="Path to persist enriched ContentDB (.pkl); loads existing docs, saves new ones")
    p.add_argument("--configs", nargs="*", default=None,
                   help="Subset of config names to run (default: all active)")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Retrieval helpers
# ──────────────────────────────────────────────────────────────────────────────

def retrieve(
    cfg: dict,
    sub_goals,
    sg_emb: dict,
    q_emb: np.ndarray,
    top_k: int,
    full_db: ContentDB,
    full_retriever: SkylineRetriever,
    mini_retriever: SkylineRetriever | None,
) -> list[tuple[Document, float]]:
    """Return up to top_k (Document, score) pairs for one query."""

    if cfg["cosine"]:
        return full_db.search(q_emb.astype("float32"), top_k=top_k)

    if not cfg["mini"]:
        # skyline_full: typed-phi over complete ContentDB
        return full_retriever.retrieve_for_subgoals(sub_goals, sg_emb, q_emb, top_k)

    # doc_skyline or doc_skyline_fallback
    assert mini_retriever is not None
    mini_hits = mini_retriever.retrieve_for_subgoals(sub_goals, sg_emb, q_emb, top_k)

    if not cfg["fallback"]:
        return mini_hits

    # Two-tier: mini_db first, full_db fills remaining slots
    seen_ids = {doc.doc_id for doc, _ in mini_hits}
    combined = list(mini_hits)
    if len(combined) < top_k:
        full_hits = full_retriever.retrieve_for_subgoals(sub_goals, sg_emb, q_emb, top_k)
        for doc, score in full_hits:
            if doc.doc_id not in seen_ids:
                combined.append((doc, score))
                seen_ids.add(doc.doc_id)
            if len(combined) >= top_k:
                break
    return combined[:top_k]


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────────────────────

def _percentile(vals: list[float], p: int) -> float:
    if not vals:
        return 0.0
    vals = sorted(vals)
    return round(vals[max(0, int(len(vals) * p / 100) - 1)], 1)


def evaluate_config(
    cfg: dict,
    precomputed: list[tuple],   # (ex, decomp, q_emb, sg_emb) | (ex, None, None, {})
    top_k: int,
    full_db: ContentDB,
    full_retriever: SkylineRetriever,
    mini_retriever: SkylineRetriever | None,
    gen_llm,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []

    for ex, decomp, q_emb, sg_emb in precomputed:
        if decomp is None or q_emb is None:
            rows.append({"qid": ex.qid, "error": "decomposition failed"})
            continue
        try:
            t0 = time.time()

            t_retr = time.time()
            hits = retrieve(cfg, decomp.sub_goals, sg_emb, q_emb, top_k,
                            full_db, full_retriever, mini_retriever)
            retrieve_ms = (time.time() - t_retr) * 1000.0

            evidence_snips = [doc.text for doc, _ in hits]
            prompt = GEN_USER_TMPL.format(
                query=ex.question,
                evidence="\n".join(f"[{i}] {s}"
                                   for i, s in enumerate(evidence_snips)) or "(none)",
            )

            t_gen = time.time()
            resp = gen_llm.generate(prompt, system=GEN_SYSTEM)
            generate_ms = (time.time() - t_gen) * 1000.0

            answer = resp.text.strip()
            gold = ex.answers[0] if ex.answers else ""
            em = exact_match(answer, [gold])
            f1 = f1_score(answer, [gold])

            rows.append({
                "qid": ex.qid,
                "query": ex.question,
                "gold": gold,
                "answer": answer,
                "em": em,
                "f1": f1,
                "latency_ms": round((time.time() - t0) * 1000.0, 1),
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": round(generate_ms, 1),
                "n_docs": len(hits),
            })
        except Exception as exc:
            log.warning("query %s failed: %s", ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})

    n_valid = sum(1 for r in rows if "error" not in r)
    lats = [r["latency_ms"] for r in rows if "latency_ms" in r]
    retrs = [r["retrieve_ms"] for r in rows if "retrieve_ms" in r]
    agg = {
        "n": len(rows),
        "n_valid": n_valid,
        "em": round(sum(r.get("em", 0) for r in rows) / max(n_valid, 1), 4),
        "f1": round(sum(r.get("f1", 0) for r in rows) / max(n_valid, 1), 4),
        "latency_p50_ms": _percentile(lats, 50),
        "latency_p95_ms": _percentile(lats, 95),
        "retrieve_p50_ms": _percentile(retrs, 50),
        "retrieve_p95_ms": _percentile(retrs, 95),
    }
    return rows, agg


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

    # ── Build shared infrastructure ────────────────────────────────────────────
    encoder_cfg = EncoderConfig(
        text_model=args.text_model,
        encoder_type=args.encoder_type,
        embedding_model=args.embedding_model,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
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
        llm_cfg=llm_cfg,
        decomp_llm_cfg=decomp_cfg,
        enrich_docs=args.enrich,
    )

    # ── Load data ─────────────────────────────────────────────────────────────
    loader = build_loader(args.dataset)
    load_kw: dict = {}
    if args.split:
        load_kw["split"] = args.split
    if args.data_path:
        load_kw["path"] = args.data_path

    examples = list(take(loader(**load_kw), args.limit))
    log.info("Loaded %d examples from %s", len(examples), args.dataset)

    # ── Seed ContentDB ────────────────────────────────────────────────────────
    seed_db_from_examples(bundle.db, bundle.text_enc, examples,
                          enricher=bundle.enricher,
                          db_cache_path=args.db_cache)
    log.info("ContentDB seeded: %d docs", len(bundle.db.doc_ids()))

    # ── Build retrievers ──────────────────────────────────────────────────────
    full_retriever = SkylineRetriever(
        db=bundle.db,
        encoder=bundle.text_enc,
        theta_tau=args.theta_tau,
        theta_omega=args.theta_omega,
    )

    mini_retriever: SkylineRetriever | None = None
    if args.doc_skyline_k != 0:
        k_arg = None if args.doc_skyline_k < 0 else args.doc_skyline_k
        doc_skyline = DocumentSkylineCache.build(
            bundle.db,
            k=k_arg,
            min_diversity=args.doc_skyline_min_diversity,
        )
        stats = doc_skyline.richness_stats()
        log.info(
            "DocumentSkylineCache: %d docs selected, richness mean=%.1f nonzero=%.0f%%",
            len(doc_skyline), stats.get("mean_richness", 0),
            stats.get("nonzero_frac", 0) * 100,
        )
        mini_retriever = doc_skyline.make_retriever(
            bundle.text_enc,
            theta_tau=args.theta_tau,
            theta_omega=args.theta_omega,
        )

    # ── Pre-compute decompositions and embeddings (shared across configs) ─────
    log.info("Pre-computing decompositions and query embeddings...")
    pipeline = bundle.pipeline
    precomputed: list[tuple] = []
    for ex in examples:
        try:
            decomp = pipeline.decomposer(ex.question)
            q_emb = bundle.text_enc.encode([ex.question])[0].astype("float32")
            sg_emb = pipeline._encode_sub_goals(decomp.sub_goals)
            precomputed.append((ex, decomp, q_emb, sg_emb))
        except Exception as e:
            log.warning("pre-compute failed for %s: %s", ex.qid, e)
            precomputed.append((ex, None, None, {}))

    n_ok = sum(1 for _, d, _, _ in precomputed if d is not None)
    log.info("Pre-compute done: %d/%d ok", n_ok, len(examples))

    # ── Select configs ────────────────────────────────────────────────────────
    active_configs = [c for c in CONFIGS
                      if not c["mini"] or mini_retriever is not None]
    if args.configs:
        names = set(args.configs)
        active_configs = [c for c in active_configs if c["name"] in names]
        if not active_configs:
            log.error("No matching configs: %s", args.configs)
            return

    # ── Run each config ───────────────────────────────────────────────────────
    summary: dict[str, dict] = {}
    for cfg in active_configs:
        name = cfg["name"]
        log.info("=== Running config: %s ===", name)

        rows, agg = evaluate_config(
            cfg, precomputed, args.top_k,
            bundle.db, full_retriever, mini_retriever,
            pipeline.gen_llm,
        )

        write_jsonl(out_dir / f"{name}_per_query.jsonl", rows)
        summary[name] = agg
        log.info(
            "%s → EM=%.3f F1=%.3f lat_p50=%.0fms retr_p50=%.0fms",
            name, agg["em"], agg["f1"],
            agg["latency_p50_ms"], agg["retrieve_p50_ms"],
        )

    # ── Write summary ─────────────────────────────────────────────────────────
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("Summary written to %s", summary_path)

    # ── Print comparison table ────────────────────────────────────────────────
    header = (
        f"{'Config':<26} {'EM':>6} {'F1':>6} "
        f"{'Lat-P50':>9} {'Lat-P95':>9} {'Retr-P50':>10} {'Retr-P95':>10}"
    )
    print("\n" + header)
    print("-" * len(header))
    for name, agg in summary.items():
        print(
            f"{name:<26} {agg['em']:>6.3f} {agg['f1']:>6.3f} "
            f"{agg['latency_p50_ms']:>9.0f} {agg['latency_p95_ms']:>9.0f} "
            f"{agg['retrieve_p50_ms']:>10.0f} {agg['retrieve_p95_ms']:>10.0f}"
        )
    print()


if __name__ == "__main__":
    main()
