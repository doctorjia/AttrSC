"""Ablation study: compare skyline fusion variants on CRAG / HotpotQA.

Usage:
    python -m experiments.exp_ablation_skyline \
        --dataset hotpotqa --limit 300 \
        --backend openai_compat --model gpt-4o-mini \
        --base-url https://api.deepseek.com/v1

Variants compared:
  geometric         : τ_conf = c × (s_q·s_a·s_k)^{1/3}   [Ours, C1]
  variance_adaptive : τ_conf = c × Σᵢ wᵢ(t)·sᵢ           [Ablation-A]
  c_eff_baseline    : Pareto skyline (old design)           [Ablation-B]
  no_alpha_attr     : geometric τ_conf, Pareto skyline      [Ablation-C]
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.metrics import exact_match, f1_score

from data_pipeline.common import build_loader, take
from experiments.common import build_pipeline

log = logging.getLogger("exp_ablation")

VARIANTS: dict[str, dict] = {
    "geometric": {
        "skyline_mode": "linear",
        "skyline_fusion": "geometric",
    },
    "variance_adaptive": {
        "skyline_mode": "linear",
        "skyline_fusion": "variance_adaptive",
    },
    "c_eff_baseline": {
        "skyline_mode": "pareto",
        "skyline_fusion": "geometric",
    },
    "no_alpha_attr": {
        "skyline_mode": "pareto",
        "skyline_fusion": "geometric",
    },
}

V2_VARIANTS: dict[str, dict] = {
    "v2_full": {
        "skyline_mode": "v2",
        "batch_size": 16,
        "score_plateau_bins": 10,
    },
    "v2_no_plateau": {
        "skyline_mode": "v2",
        "batch_size": 16,
        "score_plateau_bins": 1,
    },
    "v2_online": {
        "skyline_mode": "v2",
        "batch_size": 1,
        "score_plateau_bins": 10,
    },
}


def run_variant(variant_name: str, variant_cfg: dict, args: argparse.Namespace) -> dict:
    cache_cfg = CacheConfig(
        max_capacity=args.capacity,
        skyline_mode=variant_cfg.get("skyline_mode", "linear"),
        skyline_fusion=variant_cfg.get("skyline_fusion", "geometric"),
        async_write_back=False,  # sync for reproducibility
        score_plateau_bins=variant_cfg.get("score_plateau_bins", 10),
    )
    encoder_cfg = EncoderConfig(
        text_model=args.text_model,
        batch_size=variant_cfg.get("batch_size", 64),
    )
    llm_cfg = LLMConfig(backend=args.backend, model_id=args.model, base_url=args.base_url)

    bundle = build_pipeline(encoder_cfg=encoder_cfg, cache_cfg=cache_cfg, llm_cfg=llm_cfg)
    pipeline = bundle.pipeline

    # Load dataset using the existing build_loader / take pattern
    loader = build_loader(args.dataset)
    kw: dict = {}
    if args.split:
        kw["split"] = args.split
    examples = take(loader(limit=args.limit, **kw), args.limit)

    em_scores: list[float] = []
    f1_scores_list: list[float] = []
    cache_hits = 0
    latencies: list[float] = []

    for ex in examples:
        t0 = time.time()
        result = pipeline.run(ex.question)
        latencies.append((time.time() - t0) * 1000.0)
        if result.state == "cache_all":
            cache_hits += 1
        em_scores.append(exact_match(result.answer or "", ex.answers))
        f1_scores_list.append(f1_score(result.answer or "", ex.answers))

    pipeline.shutdown()
    n = len(examples)

    return {
        "variant": variant_name,
        "em": sum(em_scores) / n if n else 0.0,
        "f1": sum(f1_scores_list) / n if n else 0.0,
        "cache_hit_rate": cache_hits / n if n else 0.0,
        "p50_latency_ms": sorted(latencies)[n // 2] if n else 0.0,
        "p95_latency_ms": sorted(latencies)[int(n * 0.95)] if n else 0.0,
        "n_examples": n,
    }


def parse_args() -> argparse.Namespace:
    all_variants = {**VARIANTS, **V2_VARIANTS}
    p = argparse.ArgumentParser(description="AttrHC skyline fusion ablation study")
    p.add_argument("--dataset", required=True, choices=["crag", "hotpotqa", "timeqa"])
    p.add_argument("--split", default=None)
    p.add_argument("--limit", type=int, default=300)
    p.add_argument("--capacity", type=int, default=500)
    p.add_argument("--backend", default="openai_compat")
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--base-url", default=None)
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--out", default="results/ablation_skyline")
    p.add_argument(
        "--variants",
        nargs="+",
        default=list(VARIANTS.keys()),
        choices=list(all_variants.keys()),
    )
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_variants = {**VARIANTS, **V2_VARIANTS}
    all_results = []
    for name in args.variants:
        log.info("Running variant: %s", name)
        res = run_variant(name, all_variants[name], args)
        all_results.append(res)
        log.info(
            "  %s: EM=%.3f F1=%.3f hit_rate=%.3f p50=%.0fms",
            name, res["em"], res["f1"], res["cache_hit_rate"], res["p50_latency_ms"],
        )
        with open(out_dir / f"{name}_{args.dataset}.json", "w") as f:
            json.dump(res, f, indent=2)

    with open(out_dir / f"summary_{args.dataset}.json", "w") as f:
        json.dump(all_results, f, indent=2)
    log.info("Results saved to %s", out_dir)


if __name__ == "__main__":
    main()
