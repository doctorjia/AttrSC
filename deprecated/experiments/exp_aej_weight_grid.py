"""DEPRECATED EXP-N6 — AEJ weight grid sweep on attrsc_adaptive_v0.

method.tex:174 says the default weights (0.45, 0.30, 0.25) were
"selected by a small grid search." EXP-N6 is the empirical evidence for
that claim.

Matrix: w_ent × w_kw, with w_attr = 1 - w_ent - w_kw.
  w_ent ∈ {0.3, 0.4, 0.45, 0.5, 0.6}
  w_kw  ∈ {0.2, 0.25, 0.3, 0.35, 0.4}
= 5 × 5 = 25 unique configs (all give 0 ≤ w_attr ≤ 1).

Plus 2 corner configs (entity-only and attr-only) for the ablation context:
  (1.0, 0.0, 0.0)  — entity-only baseline
  (0.0, 0.0, 1.0)  — attr-only baseline
= 27 cells total.

Each cell is a fresh deprecated attrsc_adaptive_v0 run on CRAG balanced (n=700 test) with
gold warmup. We measure F1, hit rate, FP rate, by_type, AEJ intercept rate,
and per-weight config.

CLI:
    python -m deprecated.experiments.exp_aej_weight_grid \\
        --crag-dir  cache/crag_balanced \\
        --db-cache  cache/crag_enriched_local.pkl \\
        --capacity  200 \\
        --top-k     8 \\
        --threshold 0.85 \\
        --backend   openai_compat \\
        --model     gpt-4.1-mini \\
        --out       results/exp_n6_aej_weight_grid

Output:
    results/exp_n6_aej_weight_grid/exp_n6_wE{E}_wK{K}_wA{A}/summary.json
    results/exp_n6_aej_weight_grid/master_summary.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from attrhc.cache import AttrSC
from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.retrieval import ContentDB, DenseRetriever
from attrhc.utils import ensure_dir, set_seed

from data_pipeline.common import QAExample
from experiments.common import build_pipeline
from experiments.exp_crag_main import (
    _aggregate_crag,
    _print_summary_crag,
    _run_with_checkpoint,
    load_crag_dataset,
)
from experiments.exp_msmarco_balanced import (
    AttrSCAdaptiveRunner,
    _inject_warmup_attrhc,
    evaluate_attrhc,
)

log = logging.getLogger("exp_n6")

# Default 5×5 main grid (25 cells).
_DEFAULT_W_ENT = [0.30, 0.40, 0.45, 0.50, 0.60]
_DEFAULT_W_KW = [0.20, 0.25, 0.30, 0.35, 0.40]
# 2 corner cells (entity-only and attr-only) to bound the F1 range.
_CORNER_CELLS = [
    (1.0, 0.0, 0.0),    # entity-only
    (0.0, 0.0, 1.0),    # attr-only
]


def _round4(x: float) -> float:
    return round(x, 4)


def _cell_id(w_ent: float, w_kw: float, w_attr: float) -> str:
    return f"wE{_round4(w_ent)}_wK{_round4(w_kw)}_wA{_round4(w_attr)}"


def _enumerate_cells(include_corners: bool = True) -> list[tuple[float, float, float]]:
    """Enumerate all (w_ent, w_kw, w_attr) cells, sum=1 constraint.

    Returns 25 main-grid + 2 corner = 27 cells when include_corners=True.
    """
    cells: list[tuple[float, float, float]] = []
    for w_ent in _DEFAULT_W_ENT:
        for w_kw in _DEFAULT_W_KW:
            w_attr = round(1.0 - w_ent - w_kw, 4)
            if w_attr < 0:
                # 5×5 grid is constructed so w_attr is always ≥ 0, but be safe
                continue
            cells.append((w_ent, w_kw, w_attr))
    if include_corners:
        cells.extend(_CORNER_CELLS)
    return cells


# --------------------------------------------------------------------------- #
# Per-cell evaluation                                                          #
# --------------------------------------------------------------------------- #

def _evaluate_cell(
    w_ent: float,
    w_kw: float,
    w_attr: float,
    *,
    capacity: int,
    test_examples: list[QAExample],
    warmup_with_gen: list[QAExample],
    attrhc_decomposer,
    bundle,
    out_dir: Path,
    threshold: float,
    top_k: int,
) -> dict:
    """Run a single (w_ent, w_kw, w_attr) cell, return summary."""
    cell_dir = out_dir / f"exp_n6_{_cell_id(w_ent, w_kw, w_attr)}"
    summary_path = cell_dir / "summary.json"
    if summary_path.exists():
        log.info("[skip] cell %s already done", _cell_id(w_ent, w_kw, w_attr))
        return json.loads(summary_path.read_text())

    log.info("=== cell wE=%.2f wK=%.2f wA=%.2f ===", w_ent, w_kw, w_attr)
    t0 = time.perf_counter()

    # Fresh cache for each cell
    cell_cache = AttrSC(max_capacity=capacity)
    n_inj = _inject_warmup_attrhc(
        cell_cache, attrhc_decomposer, bundle.text_enc, warmup_with_gen,
    )

    runner = AttrSCAdaptiveRunner(
        bundle.retriever, bundle.pipeline.gen_llm,
        cache=cell_cache,
        decomposer=attrhc_decomposer,
        text_enc=bundle.text_enc,
        fallback_threshold=threshold,
        top_k=top_k,
        # EXP-N6: pass custom AEJ weights
        verifier_mode="aej",
        aej_entity_weight=w_ent,
        aej_keyword_weight=w_kw,
        aej_attr_weight=w_attr,
    )

    rows, agg = _run_with_checkpoint(
        evaluate_attrhc, runner, test_examples,
        f"exp_n6_{_cell_id(w_ent, w_kw, w_attr)}", cell_dir,
    )
    elapsed = time.perf_counter() - t0

    summary = {
        "cell_id": _cell_id(w_ent, w_kw, w_attr),
        "weights": {
            "w_ent": w_ent,
            "w_kw": w_kw,
            "w_attr": w_attr,
        },
        "n_test": len(test_examples),
        "n_warmup_injected": n_inj,
        "elapsed_s": round(elapsed, 1),
        "f1": agg["f1"],
        "em": agg["em"],
        "cache_hit_rate": agg["cache_hit_rate"],
        "false_positive_rate": agg["false_positive_rate"],
        "aej_intercept_rate": agg.get("aej_intercept_rate", 0.0),
        "n_aej_rejected": agg.get("n_aej_rejected", 0),
        "latency_p50_ms": agg["latency_p50_ms"],
        "by_type": agg.get("by_type", {}),
    }
    ensure_dir(cell_dir)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log.info(
        "  → F1=%.4f  hit=%.3f  FP=%.3f  aej_rej=%d  (%.0fs)",
        summary["f1"], summary["cache_hit_rate"],
        summary["false_positive_rate"], summary["n_aej_rejected"], elapsed,
    )
    return summary


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-N6 AEJ weight grid sweep")
    p.add_argument("--crag-dir", default="cache/crag_balanced")
    p.add_argument("--db-cache", default="cache/crag_enriched_local.pkl")
    p.add_argument("--capacity", type=int, default=200)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--threshold", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="openai_compat")
    p.add_argument("--model", default="gpt-4.1-mini")
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--out", default="results/exp_n6_aej_weight_grid")
    p.add_argument("--no-corners", action="store_true",
                   help="Skip the 2 corner cells (entity-only and attr-only)")
    p.add_argument("--cells", type=str, default=None,
                   help="Optional: comma-separated w_ent:w_kw pairs to run, "
                        "overrides the default 5x5 grid (e.g. '0.45:0.30,0.50:0.30')")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out)
    ensure_dir(out_dir)

    # ── Load dataset ────────────────────────────────────────────────────────
    warmup_examples, test_examples = load_crag_dataset(args.crag_dir)
    log.info("CRAG dataset: %d warmup, %d test", len(warmup_examples), len(test_examples))

    # ── Build pipeline + DB ────────────────────────────────────────────────
    encoder_cfg = EncoderConfig(text_model=args.text_model)
    llm_cfg = LLMConfig(
        backend=args.backend, model_id=args.model,
        base_url=args.base_url, api_key_env=args.api_key_env,
        seed=args.seed,
    )
    cache_cfg = CacheConfig(max_capacity=args.capacity)
    bundle = build_pipeline(
        encoder_cfg=encoder_cfg, llm_cfg=llm_cfg, cache_cfg=cache_cfg,
        decomp_llm_cfg=llm_cfg, enrich_docs=False,
    )
    bundle.pipeline.write_back = False

    prebuilt = ContentDB.load(args.db_cache)
    bundle.db.add_many(prebuilt._docs.values())
    log.info("ContentDB: %d docs loaded", len(bundle.db))

    attrhc_decomposer = RuleBasedDecomposer()

    # ── Build gold warmup pairs ─────────────────────────────────────────────
    warmup_pairs = [
        (ex.question, ex.answers[0] if ex.answers else "")
        for ex in warmup_examples
    ]
    warmup_with_gen = [
        QAExample(qid=ex.qid, question=q, answers=[a], meta=ex.meta)
        for (q, a), ex in zip(warmup_pairs, warmup_examples) if a
    ]

    # ── Enumerate cells ─────────────────────────────────────────────────────
    if args.cells:
        cells: list[tuple[float, float, float]] = []
        for tok in args.cells.split(","):
            w_ent_s, w_kw_s = tok.split(":")
            w_ent = float(w_ent_s)
            w_kw = float(w_kw_s)
            w_attr = round(1.0 - w_ent - w_kw, 4)
            cells.append((w_ent, w_kw, w_attr))
    else:
        cells = _enumerate_cells(include_corners=not args.no_corners)
    log.info("Will run %d cells", len(cells))

    # ── Run cells ──────────────────────────────────────────────────────────
    cell_summaries: list[dict] = []
    t_total = time.perf_counter()
    for w_ent, w_kw, w_attr in cells:
        summary = _evaluate_cell(
            w_ent, w_kw, w_attr,
            capacity=args.capacity,
            test_examples=test_examples,
            warmup_with_gen=warmup_with_gen,
            attrhc_decomposer=attrhc_decomposer,
            bundle=bundle,
            out_dir=out_dir,
            threshold=args.threshold,
            top_k=args.top_k,
        )
        cell_summaries.append(summary)
    total_s = time.perf_counter() - t_total

    # ── Master summary ─────────────────────────────────────────────────────
    master = {
        "metadata": {
            "n_cells": len(cell_summaries),
            "n_test": len(test_examples),
            "capacity": args.capacity,
            "threshold": args.threshold,
            "total_elapsed_s": round(total_s, 1),
        },
        "cells": cell_summaries,
    }
    master_path = out_dir / "master_summary.json"
    master_path.write_text(json.dumps(master, indent=2, ensure_ascii=False))
    log.info("Wrote master summary to %s", master_path)
    log.info("=== EXP-N6 all cells done in %.1fs ===", total_s)

    # Pretty-print rank table (F1 descending)
    ranked = sorted(cell_summaries, key=lambda s: -s["f1"])
    log.info("\n%s", "F1 ranking (top 5):")
    for r in ranked[:5]:
        log.info("  %s → F1=%.4f  hit=%.3f  FP=%.3f  aej_rej=%d",
                 r["cell_id"], r["f1"], r["cache_hit_rate"],
                 r["false_positive_rate"], r["n_aej_rejected"])


if __name__ == "__main__":
    sys.exit(main())
