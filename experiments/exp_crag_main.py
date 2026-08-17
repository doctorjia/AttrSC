"""Main experiment: AttrSC vs baselines on CRAG balanced dataset.

Reuses all runner classes and evaluation helpers from exp_msmarco_balanced;
only overrides data loading, pre-built ContentDB injection, and stratum names.

Three-stratum test set (cache/crag_balanced/test.jsonl):
  paraphrase (400)      — should hit, correct answer expected
  typed_hard_neg (150)  — different condition/entity/premise; should miss
  novel (150)           — multi-hop/set/post-processing; should miss

Warmup protocol: RAG+LLM-generated answers for all systems; costs tracked separately.
ContentDB: pre-built from CRAG pages (cache/crag_enriched_local.pkl, 9703 docs).

Configs:
  gptcache_off       — Dense RAG baseline (no cache)
  gptcache_on        — GPTCache semantic threshold + RAG on miss
  vcache_static      — vCache HNSW + static threshold + RAG on miss
  vcache_verified    — vCache HNSW + online sigmoid + RAG on miss
  attrsc_off         — Pareto skyline RAG, no cache
  attrsc_static      — AttrSC two-tier, fixed cosine threshold
  attrsc_adaptive    — AttrSC two-tier + PerEntryOnlineLearner + AEJ feedback

Usage:
    python -m experiments.exp_crag_main \\
        --crag-dir  cache/crag_balanced \\
        --db-cache  cache/crag_enriched_local.pkl \\
        --backend   openai_compat --model gpt-4.1-mini \\
        --base-url  https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --out       results/exp_crag_main_v1
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.retrieval import ContentDB, DenseRetriever
from attrhc.cache import AttrSC
from attrhc.utils import ensure_dir, set_seed

from data_pipeline.common import QAExample
from experiments.common import build_pipeline
from experiments.gptcache_wrapper import GPTCacheWrapper
from baselines.vcache import VCacheWrapper

# Import all runner/eval/helper functions from the MS MARCO experiment —
# they are dataset-agnostic (operate on QAExample + stratum metadata).
from experiments.exp_msmarco_balanced import (
    _aggregate,
    _append_checkpoint,
    _build_attrhc_entry,
    _inject_warmup_attrhc,
    _load_checkpoint,
    _print_summary,
    AttrSCAdaptiveRunner,
    AttrSCOffRunner,
    AttrSCStaticRunner,
    CategoryCacheRunner,
    ContextCacheRunner,
    CortexRunner,
    KritesRunner,
    evaluate_attrhc,
    evaluate_category_cache,
    evaluate_context_cache,
    evaluate_cortex,
    evaluate_gencache,
    evaluate_gptcache,
    evaluate_hybrid_search,
    evaluate_krites,
    evaluate_metadata_postfilter,
    evaluate_self_query,
    evaluate_vcache,
    evaluate_vcache_verified,
    GenCacheRunner,
    GPTCacheRunner,
    HybridSearchRunner,
    MetadataPostfilterRunner,
    SelfQueryRunner,
    VCacheStaticRunner,
    VCacheVerifiedRunner,
)
from baselines.gencache import GenCacheWrapper
from baselines.category_cache import CategoryCacheWrapper
from baselines.context_cache import ContextCacheWrapper
from baselines.cortex import CortexWrapper
from baselines.hybrid_search import HybridSearchRetriever
from baselines.krites import KritesWrapper
from baselines.metadata_postfilter import MetadataPostfilterRetriever
from baselines.self_query import SelfQueryRetriever

log = logging.getLogger("exp_crag_main")

# CRAG uses "typed_hard_neg"; override the stratum list used by _aggregate.
_CRAG_STRATA = ["paraphrase", "typed_hard_neg", "novel"]

# Stratum-aware cache primary metrics (v7 main + v6 main redesign).
#
# Why this design: a 3-stratum test set asks 3 different questions of the
# cache, and the right metric differs by stratum:
#
#   paraphrase: "Can the cache HIT correctly?"
#     → F1 measures cache precision@HIT (served answer matches gold).
#     → hit_rate is secondary (how often cache was tried).
#
#   typed_hard_neg / novel: "Does the cache wrongly HIT?"
#     → F1 is confounded with RAG/LLM/answer-construction quality and is
#       NOT a cache metric on this stratum. The gold answer is a *different
#       fact* from warmup by design, so F1-vs-gold has nothing to do with
#       whether the cache was right to reject.
#     → FP rate is the primary cache metric: among HITs, how many served
#       a wrong answer. (Complement: precision@HIT = 1 - FP.)
#     → hit_rate is secondary (how often the cache even tried).
#
# This dict is the single source of truth for both `_aggregate_crag` (which
# stamps the `primary` field into each stratum) and `_print_summary_crag`
# (which uses the `primary` field to pick the right metric to print).
CACHE_PRIMARY_METRICS: dict[str, str] = {
    "paraphrase": "F1",          # F1 of served answer vs gold
    "typed_hard_neg": "FP",      # false-positive rate (wrong HIT)
    "hard_neg": "FP",            # v6-v2 unified hard_neg label
    "novel": "FP",
    "high_cos_hn": "FP",         # v7 main's single stratum
}


def _aggregate_crag(rows: list[dict]) -> dict:
    """Like _aggregate() but with CRAG stratum names."""
    from experiments.exp_msmarco_balanced import _aggregate_stratum, _percentile
    valid = [r for r in rows if "error" not in r]
    nv = max(len(valid), 1)
    hits = [r for r in valid if r.get("hit", False)]
    fps = [r for r in hits if r.get("f1", 0.0) < 0.5]
    lats = [r["latency_ms"] for r in valid if "latency_ms" in r]
    n_aej_rejected = sum(r.get("n_aej_rejected", 0) for r in hits)
    hit_f1s = [r.get("f1", 0.0) for r in hits]
    # Derive strata from data when possible (so v7 main's "high_cos_hn" shows up
    # and unused v6 strata don't pollute by_type). Fall back to the canonical
    # _CRAG_STRATA list if data has no recognizable types.
    detected = [t for t in {r.get("type", "") for r in valid} if t]
    strata = detected if detected else list(_CRAG_STRATA)
    by_type: dict[str, dict] = {}
    for t in strata:
        subset = [r for r in valid if r.get("type") == t]
        sub_agg = _aggregate_stratum(subset)
        # Stamp stratum-aware primary metric (paraphrase→F1, hn/novel→FP).
        # The full numeric fields (f1, hit_rate, fp_rate) are still kept so
        # downstream code can read whichever it wants.
        sub_agg["primary"] = CACHE_PRIMARY_METRICS.get(t, "F1")
        by_type[t] = sub_agg
    # EHR = (2*para_hits − total_hits) / n_total
    # Effective Hit Rate: rewards correct hits (paraphrase), penalises wrong hits (hn/novel).
    def _stratum_hits(t: str) -> int:
        return sum(1 for r in valid if r.get("type") == t and r.get("hit", False))
    para_hits = _stratum_hits("paraphrase")
    total_hits_all = sum(1 for r in valid if r.get("hit", False))
    ehr = round((2 * para_hits - total_hits_all) / nv, 4) if nv else 0.0
    cache_hit_rate = round(len(hits) / nv, 4)
    false_positive_rate = round(len(fps) / max(len(hits), 1), 4) if hits else 0.0
    llm_gen_calls = sum(1 for r in valid if r.get("llm_called", True))
    llm_judge_calls = sum(
        1 for r in valid
        if (r.get("pre_gen_prompt_tokens", 0) + r.get("pre_gen_completion_tokens", 0)) > 0
    )
    latency_p50_ms = _percentile(lats, 50)
    latency_p95_ms = _percentile(lats, 95)
    para_hit_rate = by_type.get("paraphrase", {}).get("hit_rate", 0.0)
    f1 = round(sum(r.get("f1", 0) for r in valid) / nv, 4)

    return {
        "n": len(rows),
        "n_valid": len(valid),
        "em": round(sum(r.get("em", 0) for r in valid) / nv, 4),
        "f1": f1,
        "cache_hit_rate": cache_hit_rate,
        "false_positive_rate": false_positive_rate,
        "ehr": ehr,
        "n_aej_rejected": n_aej_rejected,
        "aej_intercept_rate": round(n_aej_rejected / max(len(hits), 1), 4) if hits else 0.0,
        "cache_answer_f1": round(sum(hit_f1s) / max(len(hit_f1s), 1), 4) if hit_f1s else 0.0,
        "latency_p50_ms": latency_p50_ms,
        "latency_p95_ms": latency_p95_ms,
        "llm_calls": llm_gen_calls,
        "llm_judge_calls": llm_judge_calls,
        "total_prompt_tokens": sum(r.get("prompt_tokens", 0) for r in valid),
        "total_completion_tokens": sum(r.get("completion_tokens", 0) for r in valid),
        "total_pre_gen_prompt_tokens": sum(r.get("pre_gen_prompt_tokens", 0) for r in valid),
        "total_pre_gen_completion_tokens": sum(r.get("pre_gen_completion_tokens", 0) for r in valid),
        "report": {
            "EHR": ehr,
            "Hit": cache_hit_rate,
            "Para Hit": para_hit_rate,
            "FP": false_positive_rate,
            "F1": f1,
            "LLM gen": llm_gen_calls,
            "LLM judge": llm_judge_calls,
            "p50(ms)": latency_p50_ms,
        },
        "by_type": by_type,
    }


def _print_summary_crag(name: str, agg: dict) -> None:
    bt = agg.get("by_type", {})
    log.info(
        "%s → F1=%.3f  hit=%.3f  FP=%.3f  EHR=%+.4f  p50=%.0fms  llm=%d",
        name, agg["f1"], agg["cache_hit_rate"], agg["false_positive_rate"],
        agg.get("ehr", 0.0), agg["latency_p50_ms"], agg["llm_calls"],
    )
    # Print stratum-aware primary metric (per CACHE_PRIMARY_METRICS).
    # For paraphrase: F1 of served vs gold (cache precision@HIT).
    # For hn/novel/high_cos_hn: FP rate (cache wrongly-HIT rate).
    # Hit rate is always shown as a secondary signal (was the cache tried?).
    if bt:
        def _primary_value(primary: str, s: dict) -> float:
            if primary == "F1":
                return s.get("f1", 0.0)
            elif primary == "FP":
                return s.get("fp_rate", 0.0)
            return 0.0
        parts = " | ".join(
            f"{t}: {s.get('primary', 'F1')}={_primary_value(s.get('primary', 'F1'), s):.3f}  hit={s.get('hit_rate', 0):.3f}"
            for t, s in bt.items()
        )
        log.info("  %s", parts)


# ── Warmup generation ─────────────────────────────────────────────────────────

def generate_warmup_answers(
    warmup_examples: list,
    retriever,
    gen_llm,
    top_k: int,
    cache_path: str | None,
    mode: str = "llm",
) -> tuple[list[tuple[str, str]], dict]:
    """Generate warmup answers, with JSONL disk cache.

    mode:
        "llm"  — retrieve + LLM generate for each warmup question (deployment-realistic)
        "gold" — use ex.answers[0] directly (oracle upper bound, no LLM calls)

    Returns:
        pairs: list of (question, answer) aligned with warmup_examples
        stats: {"calls", "prompt_tokens", "completion_tokens", "source"}
               source is "gold" in gold mode, "cache" if loaded from disk, "llm" otherwise
    """
    p = Path(cache_path) if cache_path else None

    # ── Gold mode: skip retriever and LLM, take ex.answers[0] directly ──────
    if mode == "gold":
        pairs = [
            (ex.question, ex.answers[0] if ex.answers else "")
            for ex in warmup_examples
        ]
        if p:
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("w") as f:
                for ex, (q, a) in zip(warmup_examples, pairs):
                    f.write(json.dumps({
                        "qid": ex.qid,
                        "question": q,
                        "answer": a,
                        "source": "gold",
                    }) + "\n")
        log.info("Gold warmup: %d entries (no LLM calls)", len(pairs))
        return pairs, {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "source": "gold",
        }

    # ── LLM mode: existing logic ─────────────────────────────────────────────
    from attrhc.rag.prompts import GEN_SYSTEM, GEN_USER_TMPL

    if p and p.exists():
        pairs: list[tuple[str, str]] = []
        with p.open() as f:
            for line in f:
                r = json.loads(line)
                pairs.append((r["question"], r["generated_answer"]))
        log.info("Warmup answers loaded from cache: %s (%d entries)", p, len(pairs))
        return pairs, {
            "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "source": "cache",
        }

    pairs = []
    stats: dict[str, int] = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    for ex in warmup_examples:
        docs = retriever.retrieve(ex.question, top_k=top_k)
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(docs))
        resp = gen_llm.generate(
            GEN_USER_TMPL.format(query=ex.question, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        answer = resp.text.strip()
        usage = resp.usage or {}
        pairs.append((ex.question, answer))
        stats["calls"] += 1
        stats["prompt_tokens"] += usage.get("prompt_tokens", 0)
        stats["completion_tokens"] += usage.get("completion_tokens", 0)

    if p:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w") as f:
            for ex, (q, a) in zip(warmup_examples, pairs):
                f.write(json.dumps({"qid": ex.qid, "question": q, "generated_answer": a}) + "\n")
        log.info(
            "Warmup answers saved to %s (%d entries, calls=%d, prompt_tok=%d, completion_tok=%d)",
            p, len(pairs), stats["calls"], stats["prompt_tokens"], stats["completion_tokens"],
        )

    return pairs, stats


# ── Data loading ──────────────────────────────────────────────────────────────

def load_crag_dataset(crag_dir: str) -> tuple[list[QAExample], list[QAExample]]:
    d = Path(crag_dir)
    warmup: list[QAExample] = []
    with (d / "warmup.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            warmup.append(QAExample(
                qid=r["qid"],
                question=r["question"],
                answers=r["answers"],
                meta=r.get("meta", {}),
            ))

    test: list[QAExample] = []
    with (d / "test.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            test.append(QAExample(
                qid=r["qid"],
                question=r["question"],
                answers=r["answers"],
                meta={
                    "type": r.get("type", "unknown"),
                    "original_qid": r.get("original_qid", ""),
                    **r.get("meta", {}),
                },
            ))

    counts = {t: sum(1 for e in test if e.meta["type"] == t) for t in _CRAG_STRATA}
    log.info("CRAG dataset: %d warmup, %d test (%s)",
             len(warmup), len(test),
             "  ".join(f"{t}={counts[t]}" for t in _CRAG_STRATA))
    return warmup, test


# ── Checkpoint wrapper (same pattern as MS MARCO) ────────────────────────────

def _run_with_checkpoint(evaluate_fn, runner, examples, config_name, out_dir):
    out_file = out_dir / f"{config_name}_per_query.jsonl"
    existing = _load_checkpoint(out_file)
    n_done = len(existing)
    if n_done > 0:
        log.info("[%s] Resuming from checkpoint: %d/%d done", config_name, n_done, len(examples))
    remaining = examples[n_done:]
    if remaining:
        new_rows, _ = evaluate_fn(runner, remaining, config_name)
        _append_checkpoint(out_file, new_rows)
    all_rows = existing + _load_checkpoint(out_file)[n_done:]
    return all_rows, _aggregate_crag(all_rows)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AttrSC main experiment on CRAG balanced dataset")
    p.add_argument("--crag-dir",  default="cache/crag_balanced",
                   help="Directory containing warmup.jsonl and test.jsonl")
    p.add_argument("--db-cache",  default="cache/crag_enriched_local.pkl",
                   help="Pre-built CRAG ContentDB pkl (required)")
    p.add_argument("--capacity",  type=int,   default=200)
    p.add_argument("--top-k",     type=int,   default=8)
    p.add_argument("--threshold", type=float, default=0.85,
                   help="Cosine threshold for GPTCache / vCache / AttrSC-static")
    p.add_argument("--seed",      type=int,   default=42)
    p.add_argument("--backend",   default="openai_compat")
    p.add_argument("--model",     default="gpt-4.1-mini")
    p.add_argument("--base-url",  default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--out",       default="results/exp_crag_main_v1")
    p.add_argument("--configs",   nargs="*", default=None,
                   help="Subset of configs to run (default: all). Choices: "
                        "gptcache_off gptcache_on vcache_static vcache_verified "
                        "attrsc_off attrsc_static attrsc_adaptive gencache")
    p.add_argument("--gencache-prompt-sim", type=float, default=0.8,
                   help="GenCache prompt similarity threshold (default 0.8)")
    p.add_argument("--gencache-output-sim", type=float, default=0.75,
                   help="GenCache output similarity threshold (default 0.75)")
    p.add_argument("--gencache-min-examples", type=int, default=4,
                   help="GenCache nu: exemplars required before CodeGenLLM (default 4)")
    p.add_argument("--gencache-gamma", type=float, default=0.5,
                   help="GenCache ValidLLM acceptance fraction gamma (default 0.5)")
    p.add_argument("--gencache-max-reflections", type=int, default=30,
                   help="GenCache CodeGenLLM retry limit rho (default 30)")
    p.add_argument("--judge-model", default="gpt-4.1-mini",
                   help="LLM model id for Cortex / Krites judge (default gpt-4.1-mini)")
    p.add_argument("--cortex-sim", type=float, default=0.9,
                   help="Cortex Stage-1 cosine threshold (default 0.9)")
    p.add_argument("--krites-sigma-min", type=float, default=0.0,
                   help="Krites grey-zone lower bound σ_min (default 0.0)")
    p.add_argument("--warmup-generated",
                   default="cache/crag_warmup_generated.jsonl",
                   help="Generated warmup answers JSONL; auto-generated if absent")
    p.add_argument("--warmup-mode", choices=["llm", "gold"], default="llm",
                   help="llm = LLM-generated warmup answers (deployment-realistic); "
                        "gold = gold answer ex.answers[0] (oracle upper bound)")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out)
    ensure_dir(out_dir)

    warmup_examples, test_examples = load_crag_dataset(args.crag_dir)

    all_configs = [
        "gptcache_off", "gptcache_on",
        "vcache_static", "vcache_verified",
        "attrsc_off", "attrsc_static", "attrsc_adaptive",
        "gencache", "category_cache", "context_cache", "cortex", "krites",
        "metadata_postfilter", "hybrid_search", "self_query",
    ]
    active = set(args.configs) if args.configs else set(all_configs)
    log.info("Active configs: %s", sorted(active))

    # ── Build pipeline bundle (encoder + LLM + empty DB) ─────────────────────
    encoder_cfg = EncoderConfig(text_model=args.text_model)
    llm_cfg = LLMConfig(
        backend=args.backend,
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )
    cache_cfg = CacheConfig(max_capacity=args.capacity)

    bundle = build_pipeline(
        encoder_cfg=encoder_cfg,
        llm_cfg=llm_cfg,
        cache_cfg=cache_cfg,
        decomp_llm_cfg=llm_cfg,
        enrich_docs=False,   # DB already enriched offline
    )
    bundle.pipeline.write_back = False

    # ── Load pre-built CRAG ContentDB ────────────────────────────────────────
    log.info("Loading pre-built ContentDB from %s ...", args.db_cache)
    prebuilt = ContentDB.load(args.db_cache)
    # Populate the bundle's DB (which retriever already holds a reference to)
    bundle.db.add_many(prebuilt._docs.values())
    log.info("ContentDB ready: %d docs", len(bundle.db))

    dense_retriever = DenseRetriever(db=bundle.db, encoder=bundle.text_enc)
    gen_llm = bundle.pipeline.gen_llm

    # ── Judge LLM for Cortex + Krites (shared) ───────────────────────────────
    judge_llm = None
    if any(c in active for c in ("cortex", "krites")):
        from attrhc.llm.base import build_llm
        judge_llm_cfg = LLMConfig(
            backend=args.backend,
            model_id=args.judge_model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
        )
        judge_llm = build_llm(judge_llm_cfg)
        log.info("Judge LLM: %s (for Cortex/Krites)", args.judge_model)

    # ── Generate warmup answers (LLM or gold, cached to disk) ────────────────
    warmup_pairs, warmup_gen_stats = generate_warmup_answers(
        warmup_examples, dense_retriever, gen_llm, args.top_k, args.warmup_generated,
        mode=args.warmup_mode,
    )

    # ── Warmup: inject LLM-generated answers into each cache ─────────────────
    attrhc_decomposer = RuleBasedDecomposer()

    gptcache: GPTCacheWrapper | None = None
    if "gptcache_on" in active or "gptcache_off" in active:
        gptcache = GPTCacheWrapper(capacity=args.capacity, threshold=args.threshold)
    if "gptcache_on" in active:
        for question, gen_ans in warmup_pairs:
            if gen_ans:
                gptcache.insert(question, gen_ans)
        log.info("GPTCache: %d warmup entries (threshold=%.2f)", gptcache.size, args.threshold)

    vcache_static: VCacheWrapper | None = None
    if "vcache_static" in active:
        vcache_static = VCacheWrapper(
            capacity=args.capacity, policy="static",
            threshold=args.threshold, model_name=args.text_model,
        )
        for question, gen_ans in warmup_pairs:
            if gen_ans:
                vcache_static.insert(question, gen_ans)
        log.info("vCache static: %d warmup entries", vcache_static.size)

    vcache_verified: VCacheWrapper | None = None
    if "vcache_verified" in active:
        vcache_verified = VCacheWrapper(
            capacity=args.capacity, policy="verified",
            delta=0.02, model_name=args.text_model,
        )
        for question, gen_ans in warmup_pairs:
            if gen_ans:
                vcache_verified.insert(question, gen_ans)
        log.info("vCache verified: %d warmup entries", vcache_verified.size)

    gencache_inst: GenCacheWrapper | None = None
    if "gencache" in active:
        log.info("Building GenCache (all-MiniLM-L6-v2, prompt_sim=%.2f, output_sim=%.2f) ...",
                 args.gencache_prompt_sim, args.gencache_output_sim)
        gencache_inst = GenCacheWrapper(
            capacity=args.capacity,
            prompt_sim=args.gencache_prompt_sim,
            output_sim=args.gencache_output_sim,
            codegen_llm=gen_llm,
            valid_llm=gen_llm,
            min_examples=args.gencache_min_examples,
            validation_threshold=args.gencache_gamma,
            max_reflections=args.gencache_max_reflections,
        )
        for question, gen_ans in warmup_pairs:
            if gen_ans:
                gencache_inst.insert(question, gen_ans)
        log.info(
            "GenCache: %d entries in %d clusters, %d validated programs "
            "(CodeGenLLM calls=%d, ValidLLM calls=%d)",
            gencache_inst.size,
            gencache_inst._db.n_clusters,
            gencache_inst.n_programs,
            gencache_inst.codegen_calls,
            gencache_inst.validation_calls,
        )

    attrsc_cache: AttrSC | None = None
    if any(c in active for c in ("attrsc_static", "attrsc_adaptive", "attrsc_off")):
        attrsc_cache = AttrSC(max_capacity=args.capacity)
        warmup_with_gen = [
            QAExample(qid=ex.qid, question=q, answers=[a], meta=ex.meta)
            for (q, a), ex in zip(warmup_pairs, warmup_examples)
            if a
        ]
        n_inj = _inject_warmup_attrhc(
            attrsc_cache, attrhc_decomposer, bundle.text_enc, warmup_with_gen,
        )
        log.info("AttrSC: %d warmup entries injected", n_inj)

    category_cache_inst: CategoryCacheWrapper | None = None
    if "category_cache" in active:
        category_cache_inst = CategoryCacheWrapper(
            capacity=args.capacity, threshold=args.threshold,
        )
        for (question, gen_ans), ex in zip(warmup_pairs, warmup_examples):
            if gen_ans:
                domain = ex.meta.get("domain", "default")
                category_cache_inst.insert(question, gen_ans, category=domain)
        log.info("CategoryCache: %d warmup entries", category_cache_inst.size)

    context_cache_inst: ContextCacheWrapper | None = None
    if "context_cache" in active:
        context_cache_inst = ContextCacheWrapper(
            capacity=args.capacity, threshold=args.threshold,
        )
        for question, gen_ans in warmup_pairs:
            if gen_ans:
                context_cache_inst.insert(question, gen_ans)
        log.info("ContextCache: %d warmup entries (threshold=%.2f)",
                 context_cache_inst.size, args.threshold)

    cortex_inst: CortexWrapper | None = None
    if "cortex" in active:
        cortex_inst = CortexWrapper(
            capacity=args.capacity,
            sim_threshold=args.cortex_sim,
            judge_llm=judge_llm,
        )
        for question, gen_ans in warmup_pairs:
            if gen_ans:
                cortex_inst.insert(question, gen_ans)
        log.info("Cortex: %d warmup entries (sim_threshold=%.2f)",
                 cortex_inst.size, args.cortex_sim)

    krites_inst: KritesWrapper | None = None
    if "krites" in active:
        krites_inst = KritesWrapper(
            capacity=args.capacity,
            threshold=args.threshold,
            sigma_min=args.krites_sigma_min,
        )
        for question, gen_ans in warmup_pairs:
            if gen_ans:
                krites_inst.insert_static(question, gen_ans)
        log.info("Krites: %d static warmup entries (threshold=%.2f, σ_min=%.2f)",
                 len(krites_inst._static), args.threshold, args.krites_sigma_min)

    # ── Run experiments ───────────────────────────────────────────────────────
    summary: dict[str, dict] = {}

    if "gptcache_off" in active:
        log.info("=== gptcache_off ===")
        runner = GPTCacheRunner(dense_retriever, gen_llm, cache=None, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_gptcache, runner, test_examples,
                                          "gptcache_off", out_dir)
        summary["gptcache_off"] = agg
        _print_summary_crag("gptcache_off", agg)

    if "gptcache_on" in active:
        log.info("=== gptcache_on ===")
        runner = GPTCacheRunner(dense_retriever, gen_llm, cache=gptcache, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_gptcache, runner, test_examples,
                                          "gptcache_on", out_dir)
        summary["gptcache_on"] = agg
        _print_summary_crag("gptcache_on", agg)

    if "vcache_static" in active:
        log.info("=== vcache_static ===")
        runner = VCacheStaticRunner(dense_retriever, gen_llm,
                                    cache=vcache_static, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_vcache, runner, test_examples,
                                          "vcache_static", out_dir)
        summary["vcache_static"] = agg
        _print_summary_crag("vcache_static", agg)

    if "vcache_verified" in active:
        log.info("=== vcache_verified ===")
        runner = VCacheVerifiedRunner(dense_retriever, gen_llm,
                                      cache=vcache_verified, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_vcache_verified, runner, test_examples,
                                          "vcache_verified", out_dir)
        summary["vcache_verified"] = agg
        _print_summary_crag("vcache_verified", agg)

    if "attrsc_off" in active:
        log.info("=== attrsc_off ===")
        runner = AttrSCOffRunner(
            pipeline=bundle.pipeline, decomposer=attrhc_decomposer, top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(evaluate_attrhc, runner, test_examples,
                                          "attrsc_off", out_dir)
        summary["attrsc_off"] = agg
        _print_summary_crag("attrsc_off", agg)

    if "attrsc_static" in active:
        log.info("=== attrsc_static ===")
        runner = AttrSCStaticRunner(
            bundle.retriever, gen_llm,  # AttrRetriever (typed AND-filter)
            cache=attrsc_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            cosine_threshold=args.threshold,
            top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(evaluate_attrhc, runner, test_examples,
                                          "attrsc_static", out_dir)
        summary["attrsc_static"] = agg
        _print_summary_crag("attrsc_static", agg)

    if "attrsc_adaptive" in active:
        log.info("=== attrsc_adaptive ===")
        # Fresh cache + fresh learner (no threshold sharing with attrsc_static)
        adaptive_cache = AttrSC(max_capacity=args.capacity)
        n_inj = _inject_warmup_attrhc(
            adaptive_cache, attrhc_decomposer, bundle.text_enc, warmup_with_gen,
        )
        log.info("AttrSC-adaptive: %d warmup entries injected", n_inj)
        runner = AttrSCAdaptiveRunner(
            bundle.retriever, gen_llm,  # AttrRetriever (typed AND-filter)
            cache=adaptive_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            fallback_threshold=args.threshold,
            top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(evaluate_attrhc, runner, test_examples,
                                          "attrsc_adaptive", out_dir)
        summary["attrsc_adaptive"] = agg
        _print_summary_crag("attrsc_adaptive", agg)

    if "gencache" in active:
        log.info("=== gencache ===")
        runner = GenCacheRunner(dense_retriever, gen_llm, cache=gencache_inst, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_gencache, runner, test_examples,
                                          "gencache", out_dir)
        summary["gencache"] = agg
        _print_summary_crag("gencache", agg)

    if "category_cache" in active:
        log.info("=== category_cache ===")
        runner = CategoryCacheRunner(dense_retriever, gen_llm,
                                     cache=category_cache_inst, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_category_cache, runner, test_examples,
                                          "category_cache", out_dir)
        summary["category_cache"] = agg
        _print_summary_crag("category_cache", agg)

    if "context_cache" in active:
        log.info("=== context_cache ===")
        runner = ContextCacheRunner(dense_retriever, gen_llm,
                                    cache=context_cache_inst, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_context_cache, runner, test_examples,
                                          "context_cache", out_dir)
        summary["context_cache"] = agg
        _print_summary_crag("context_cache", agg)

    if "cortex" in active:
        log.info("=== cortex ===")
        runner = CortexRunner(dense_retriever, gen_llm, cache=cortex_inst, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_cortex, runner, test_examples,
                                          "cortex", out_dir)
        summary["cortex"] = agg
        _print_summary_crag("cortex", agg)

    if "krites" in active:
        log.info("=== krites ===")
        runner = KritesRunner(dense_retriever, gen_llm, cache=krites_inst,
                              judge_llm=judge_llm, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_krites, runner, test_examples,
                                          "krites", out_dir)
        summary["krites"] = agg
        _print_summary_crag("krites", agg)

    # EXP-N2 obvious baselines
    if "metadata_postfilter" in active:
        log.info("=== metadata_postfilter (EXP-N2) ===")
        mp_retriever = MetadataPostfilterRetriever(
            db=bundle.db, encoder=bundle.text_enc, top_k=args.top_k)
        runner = MetadataPostfilterRunner(mp_retriever, gen_llm, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_metadata_postfilter, runner, test_examples,
                                          "metadata_postfilter", out_dir)
        summary["metadata_postfilter"] = agg
        _print_summary_crag("metadata_postfilter", agg)

    if "hybrid_search" in active:
        log.info("=== hybrid_search (EXP-N2) ===")
        hs_retriever = HybridSearchRetriever(
            db=bundle.db, encoder=bundle.text_enc, top_k=args.top_k)
        runner = HybridSearchRunner(hs_retriever, gen_llm, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_hybrid_search, runner, test_examples,
                                          "hybrid_search", out_dir)
        summary["hybrid_search"] = agg
        _print_summary_crag("hybrid_search", agg)

    if "self_query" in active:
        log.info("=== self_query (EXP-N2) ===")
        sq_retriever = SelfQueryRetriever(
            db=bundle.db, encoder=bundle.text_enc, top_k=args.top_k)
        runner = SelfQueryRunner(sq_retriever, gen_llm, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_self_query, runner, test_examples,
                                          "self_query", out_dir)
        summary["self_query"] = agg
        _print_summary_crag("self_query", agg)

    # ── Save summary ──────────────────────────────────────────────────────────
    source = warmup_gen_stats.get("source", "cache" if not warmup_gen_stats else "llm")
    summary["warmup_generation"] = {
        "mode": args.warmup_mode,
        "source": source,
        "calls": warmup_gen_stats.get("calls", 0),
        "prompt_tokens": warmup_gen_stats.get("prompt_tokens", 0),
        "completion_tokens": warmup_gen_stats.get("completion_tokens", 0),
        "loaded_from_cache": (source == "cache"),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log.info("Summary saved → %s", summary_path)

    # Pretty-print table
    log.info("\n%-28s %6s %6s %6s %8s %8s %8s %8s %8s",
             "config", "F1", "hit", "FP", "para_hit", "hn_hit", "nov_hit",
             "gen_tok", "pre_tok")
    log.info("-" * 96)
    for cfg, agg in summary.items():
        if cfg == "warmup_generation":
            continue
        bt = agg.get("by_type", {})
        gen_tok = (agg.get("total_prompt_tokens", 0) +
                   agg.get("total_completion_tokens", 0)) // 1000
        pre_tok = (agg.get("total_pre_gen_prompt_tokens", 0) +
                   agg.get("total_pre_gen_completion_tokens", 0)) // 1000
        log.info("%-28s %6.3f %6.3f %6.3f %8.3f %8.3f %8.3f %8dk %8dk",
                 cfg,
                 agg["f1"], agg["cache_hit_rate"], agg["false_positive_rate"],
                 bt.get("paraphrase", {}).get("hit_rate", 0),
                 bt.get("typed_hard_neg", {}).get("hit_rate", 0),
                 bt.get("novel", {}).get("hit_rate", 0),
                 gen_tok, pre_tok)

    wg = summary["warmup_generation"]
    wg_tok = (wg["prompt_tokens"] + wg["completion_tokens"]) // 1000
    if wg.get("source") == "cache":
        cache_note = "[loaded from cache]"
    elif wg.get("mode") == "gold":
        cache_note = f"[mode=gold, no LLM]"
    else:
        cache_note = ""
    log.info(
        "warmup_generation: mode=%s  calls=%d  prompt_tok=%dk  completion_tok=%dk  %s",
        wg.get("mode", "?"),
        wg["calls"], wg["prompt_tokens"] // 1000, wg["completion_tokens"] // 1000,
        cache_note,
    )


if __name__ == "__main__":
    main()
