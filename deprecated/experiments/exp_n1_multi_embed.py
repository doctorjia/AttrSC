"""EXP-N1: Multi-Embedder Robustness Sweep (REVIEW M4).

Varies the text embedder (BGE / ALBERT / mpnet) × system
(AttrSC / GPTCache) × cosine threshold τ, to test whether
AttrSC's typed-attribute hard-gate advantage is robust across
embedder quality.

Each cell is a single end-to-end run on CRAG balanced (200 query
subset to keep runtime manageable). The harness writes a
per-cell summary.json under the OUT dir, and a master_summary.json
that aggregates the 18 cells into a single table.

Usage:
  python -m experiments.exp_n1_multi_embed \\
      --db-caches cache/crag_enriched_local.pkl,cache/crag_enriched_albert.pkl,cache/crag_enriched_mpnet.pkl \\
      --systems attrsc_static,gptcache_on \\
      --thresholds 0.70,0.80,0.85 \\
      --n-test 200 \\
      --out results/exp_n1_multi_embed

Matrix: 3 embedders × 2 systems × 3 τ = 18 cells.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

# Re-use the same dataset + DB + LLM setup as exp_crag_main
from data_pipeline.common import QAExample
from experiments.exp_crag_main import (
    _aggregate_crag,
    _inject_warmup_attrhc,
    _print_summary_crag,
    _run_with_checkpoint,
    load_crag_dataset,
)
from experiments.exp_msmarco_balanced import (
    AttrSCStaticRunner,
    GPTCacheRunner,
    evaluate_attrhc,
    evaluate_gptcache,
)
from attrhc.cache import AttrSC
from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.encoders.text_encoder import TextEncoder
from attrhc.llm.base import build_llm
from attrhc.retrieval import ContentDB
from attrhc.retrieval.skyline_retriever import SkylineRetriever
from experiments.common import build_pipeline
from attrhc.utils import ensure_dir, set_seed

log = logging.getLogger("exp_n1_multi_embed")


# ── Variant resolvers ────────────────────────────────────────────────────────

def _resolve_embedders(raw: str) -> list[tuple[str, Path]]:
    """Parse --db-caches into [(name, pkl_path), ...]."""
    out: list[tuple[str, Path]] = []
    for entry in raw.split(","):
        p = Path(entry.strip())
        if not p.exists():
            raise SystemExit(f"db-cache not found: {p}")
        # Use file stem as name (e.g. "crag_enriched_albert" → "albert")
        stem = p.stem.replace("crag_enriched_", "")
        out.append((stem, p))
    if not out:
        raise SystemExit("--db-caches must list at least 1 pkl")
    return out


def _resolve_systems(raw: str) -> list[str]:
    """Parse --systems into a list of AttrSC / GPTCache / vCache / attrsc_adaptive."""
    out = [s.strip() for s in raw.split(",") if s.strip()]
    allowed = {"attrsc_static", "attrsc_adaptive", "gptcache_on", "vcache_static"}
    for s in out:
        if s not in allowed:
            raise SystemExit(f"unknown --systems value: {s!r}; allowed: {allowed}")
    if not out:
        raise SystemExit("--systems must list at least 1 system")
    return out


def _resolve_thresholds(raw: str) -> list[float]:
    out: list[float] = []
    for s in raw.split(","):
        try:
            t = float(s.strip())
        except ValueError:
            raise SystemExit(f"--thresholds: {s!r} not float")
        if not 0.0 < t < 1.0:
            raise SystemExit(f"--thresholds: {t} out of (0, 1)")
        out.append(t)
    if not out:
        raise SystemExit("--thresholds must list at least 1 value")
    return out


# ── Run a single cell ────────────────────────────────────────────────────────

def _run_cell(
    embedder_name: str, db_cache: Path,
    system: str, threshold: float,
    examples: list[QAExample],
    gen_llm, warmup_pairs: list[tuple[str, str]],
    args,
) -> dict:
    """Run one (embedder, system, τ) cell; return the per-cell summary dict."""
    bundle_overlay = {"db_cache": db_cache, "threshold": threshold}
    log.info(
        "Cell: embedder=%s system=%s τ=%.2f db=%s",
        embedder_name, system, threshold, db_cache,
    )

    # Re-build the pipeline bundle with this cell's db_cache.
    encoder_cfg = EncoderConfig(text_model=args.text_model)  # BGE for BGE baseline
    llm_cfg = LLMConfig(
        backend=args.backend,
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        seed=args.seed,
    )
    cache_cfg = CacheConfig(max_capacity=args.capacity)
    bundle = build_pipeline(
        encoder_cfg=encoder_cfg, llm_cfg=llm_cfg, cache_cfg=cache_cfg,
        decomp_llm_cfg=llm_cfg, enrich_docs=False,
    )
    bundle.pipeline.write_back = False
    prebuilt = ContentDB.load(str(db_cache))
    bundle.db.add_many(prebuilt._docs.values())
    # _matrix is None until first retrieve (which calls _rebuild). Use
    # bundle.db.dim (set at construction) for the log.
    log.info("  loaded db: %d docs, dim=%d", len(bundle.db), bundle.db.dim)

    skyline = SkylineRetriever(db=bundle.db, encoder=bundle.text_enc)
    gen_llm = bundle.pipeline.gen_llm
    decomposer = RuleBasedDecomposer()

    # Cache (only for systems that need it)
    cache = None
    if system in ("attrsc_static", "attrsc_adaptive", "gptcache_on", "vcache_static"):
        cache = AttrSC(max_capacity=args.capacity, decay_lambda=1e-4)
        # Inject warmup (gold answer injection; LLM call skipped)
        warmup_with_gen = [
            QAExample(qid=ex.qid, question=q, answers=[a], meta=ex.meta)
            for (q, a), ex in zip(warmup_pairs, examples[: len(warmup_pairs)])
            if a
        ]
        n_inj = _inject_warmup_attrhc(cache, decomposer, bundle.text_enc, warmup_with_gen)
        log.info("  cache injected: %d entries", n_inj)

    # Build the runner for this system
    if system == "attrsc_static":
        runner = AttrSCStaticRunner(
            skyline, gen_llm, cache=cache,
            decomposer=decomposer, text_enc=bundle.text_enc,
            cosine_threshold=threshold, top_k=args.top_k,
        )
    elif system == "gptcache_on":
        from experiments.gptcache_wrapper import GPTCacheWrapper
        cache = GPTCacheWrapper(
            capacity=args.capacity, threshold=threshold,
        )
        for question, gen_ans in warmup_pairs:
            if gen_ans:
                cache.insert(question, gen_ans)
        runner = GPTCacheRunner(
            bundle.retriever, gen_llm, cache=cache, top_k=args.top_k,
        )
    else:
        raise NotImplementedError(f"system={system} not yet wired in N1 harness")

    # Run
    rows, agg = _run_with_checkpoint(
        evaluate_attrhc if system.startswith("attrhc") else evaluate_gptcache,
        runner, examples, system, Path(args.out) / f"{embedder_name}_{system}_t{int(threshold*100)}",
    )
    return {
        "embedder": embedder_name,
        "system": system,
        "threshold": threshold,
        "summary": agg,
    }


# ── Main ───────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-N1 multi-embedder sweep")
    p.add_argument("--crag-dir", default="cache/crag_balanced")
    p.add_argument("--db-caches", required=True,
                   help="Comma-separated list of corpus pkl paths. "
                        "File stem (after 'crag_enriched_') is used as embedder name.")
    p.add_argument("--systems", default="attrsc_static,gptcache_on")
    p.add_argument("--thresholds", default="0.70,0.80,0.85")
    p.add_argument("--n-test", type=int, default=200,
                   help="Number of test queries per cell (default 200)")
    p.add_argument("--out", required=True, help="Output root directory")
    p.add_argument("--capacity", type=int, default=200)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5",
                   help="Default embedder (used when db-cache doesn't override). "
                        "Note: most cells use the db-cache's stored embeddings.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="openai_compat")
    p.add_argument("--model", default="gpt-4.1-mini")
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--dry-run", action="store_true",
                   help="List cells that would run, then exit")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)

    embedders = _resolve_embedders(args.db_caches)
    systems = _resolve_systems(args.systems)
    thresholds = _resolve_thresholds(args.thresholds)
    log.info("Cells: %d embedders × %d systems × %d thresholds = %d total",
             len(embedders), len(systems), len(thresholds),
             len(embedders) * len(systems) * len(thresholds))

    if args.dry_run:
        for emb, db in embedders:
            for sys_name in systems:
                for t in thresholds:
                    cell = f"{emb}_{sys_name}_t{int(t*100)}"
                    log.info("would run: %s", cell)
        return

    # Load dataset + warmup (gold)
    full_warmup, full_test = load_crag_dataset(args.crag_dir)
    test_examples = full_test[: args.n_test]
    warmup_pairs = [
        (ex.question, ex.answers[0] if ex.answers else "")
        for ex in full_warmup
    ]
    log.info("Loaded %d warmup, %d test queries (using first %d)",
             len(full_warmup), len(full_test), args.n_test)

    # Build LLM once (reused across cells)
    llm_cfg = LLMConfig(
        backend=args.backend, model_id=args.model,
        base_url=args.base_url, api_key_env=args.api_key_env, seed=args.seed,
    )
    gen_llm = build_llm(llm_cfg)

    out_dir = Path(args.out)
    ensure_dir(out_dir)
    cells: list[dict] = []
    for emb, db in embedders:
        for sys_name in systems:
            for t in thresholds:
                cell_dir = out_dir / f"{emb}_{sys_name}_t{int(t*100)}"
                summary_path = cell_dir / "summary.json"
                if summary_path.exists():
                    log.info("Cell %s already done, skipping", cell_dir.name)
                    cells.append({
                        "embedder": emb, "system": sys_name, "threshold": t,
                        "summary": json.loads(summary_path.read_text()),
                    })
                    continue
                try:
                    res = _run_cell(
                        emb, db, sys_name, t, test_examples,
                        gen_llm, warmup_pairs, args,
                    )
                    # Save per-cell summary
                    ensure_dir(cell_dir)
                    summary_path.write_text(json.dumps(res["summary"], indent=2))
                    cells.append(res)
                except Exception as exc:
                    log.error("Cell %s FAILED: %s", cell_dir.name, exc)
                    cells.append({
                        "embedder": emb, "system": sys_name, "threshold": t,
                        "error": str(exc),
                    })

    # Master summary: cross-cell table
    master = {
        "config": {
            "embedders": [e[0] for e in embedders],
            "systems": systems,
            "thresholds": thresholds,
            "n_test": args.n_test,
            "model": args.model,
        },
        "cells": cells,
    }
    master_path = out_dir / "master_summary.json"
    master_path.write_text(json.dumps(master, indent=2, ensure_ascii=False))
    log.info("Master summary saved → %s", master_path)

    # Print summary table
    print("\n=== EXP-N1 Results Summary ===")
    print(f"{'embedder':10s} {'system':20s} {'τ':>6s} {'F1':>8s} {'paraF1':>8s} {'hnF1':>8s} {'novelF1':>8s} {'hit':>6s}")
    for c in cells:
        if "error" in c:
            print(f"  {c['embedder']:10s} {c['system']:20s} {c['threshold']:>6.2f} ERROR: {c['error'][:50]}")
            continue
        s = c["summary"]
        bt = s.get("by_type", {})
        print(f"  {c['embedder']:10s} {c['system']:20s} {c['threshold']:>6.2f} "
              f"{s.get('f1', 0):>8.4f} {bt.get('paraphrase', {}).get('f1', 0):>8.4f} "
              f"{bt.get('typed_hard_neg', {}).get('f1', 0):>8.4f} "
              f"{bt.get('novel', {}).get('f1', 0):>8.4f} "
              f"{s.get('cache_hit_rate', 0):>6.3f}")


if __name__ == "__main__":
    main()
