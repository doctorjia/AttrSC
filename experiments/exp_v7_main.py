"""v7 main — High-cos typed_hard_neg evaluation harness.

Runs the v6 12-system comparison on the high-cosine hn set (produced by
gen_v7_hn.py + filter_v7_hn.py). The new hn set is designed to have BGE
cosine > 0.85 with the warmup query, so the cosine threshold (default
0.85) ALONE cannot reject them. This isolates the hard gate's
contribution: systems with typed-attribute hard gates should still
reject (FP low), systems without should wrongly hit (FP high).

CLI:
    python -m experiments.exp_v7_main \\
        --hn-set cache/crag_balanced/v7_test.jsonl \\
        --crag-dir cache/crag_balanced \\
        --db-cache cache/crag_enriched_local.pkl \\
        --threshold 0.85 \\
        --out results/exp_v7_main

Output:
    results/exp_v7_main/<system>_per_query.jsonl
    results/exp_v7_main/summary.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

from attrhc.cache import AttrHC
from attrhc.cache.online_learner import PerEntryOnlineLearner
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
)
from experiments.exp_msmarco_balanced import (
    AttrHCAdaptiveRunner,
    AttrHCAdaptiveV8Runner,
    AttrHCAdaptiveV5Runner,
    AttrHCOffRunner,
    AttrHCStaticRunner,
    CategoryCacheRunner,
    ContextCacheRunner,
    CortexRunner,
    GenCacheRunner,
    GPTCacheRunner,
    KritesRunner,
    VCacheStaticRunner,
    VCacheVerifiedRunner,
    _inject_warmup_attrhc,
    _inject_warmup_with_calibration,
    _inject_warmup_with_calibration_v8,
    evaluate_attrhc,
    evaluate_attrhc_v8,
    evaluate_attrhc_v5,
    evaluate_category_cache,
    evaluate_context_cache,
    evaluate_cortex,
    evaluate_gencache,
    evaluate_gptcache,
    evaluate_krites,
    evaluate_vcache,
    evaluate_vcache_verified,
)
from attrhc.cache.online_learner_v8 import PerEntryOnlineLearnerV8
from experiments.gptcache_wrapper import GPTCacheWrapper
from baselines.vcache import VCacheWrapper
from baselines.gencache import GenCacheWrapper
from baselines.category_cache import CategoryCacheWrapper
from baselines.context_cache import ContextCacheWrapper
from baselines.cortex import CortexWrapper
from baselines.krites import KritesWrapper

log = logging.getLogger("v7_main")


# --------------------------------------------------------------------------- #
# Test set loading                                                             #
# --------------------------------------------------------------------------- #

def load_hn_set(path: str) -> list[QAExample]:
    """Load the high-cos hn JSONL into QAExample list."""
    out: list[QAExample] = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            out.append(QAExample(
                qid=d.get("qid", f"hn_{len(out)}"),
                question=d["question"],
                answers=d.get("answers", []),
                meta={
                    "type": "high_cos_hn",
                    "src_qid": d.get("src_qid", ""),
                    "cosine": d.get("cosine", 0.0),
                    **d.get("meta", {}),
                },
            ))
    return out


def load_v6v2_stratum(path: str, type_label: str) -> list[QAExample]:
    """Load a v6-v2 test stratum (paraphrase | hn | novel) into QAExample list.

    Schema: each row has {qid, question, answer} (schema-tolerant via _load_one).
    """
    out: list[QAExample] = []
    with open(path) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            d = json.loads(line)
            q = d.get("question") or d.get("q") or ""
            a = d.get("answer") or d.get("a") or ""
            if not q:
                continue
            answers = d.get("answers") or ([a] if a else [])
            out.append(QAExample(
                qid=d.get("qid", f"{type_label}_{i}"),
                question=q,
                answers=answers,
                meta={
                    "type": type_label,
                    "src_qid": d.get("src_qid") or d.get("original_qid") or "",
                    "cosine": d.get("cosine", 0.0),
                    **d.get("meta", {}),
                },
            ))
    return out


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v7 main high-cos hn evaluation")
    p.add_argument("--hn-set", default="cache/crag_balanced/v7_test.jsonl",
                   help="High-cos hn JSONL (from filter_v7_hn.py)")
    # v6-v2 calibration data (optional; only used for attrhc_adaptive when set)
    p.add_argument("--warmup-paraphrase-file", default=None,
                   help="v6-v2 warmup paraphrase JSONL (calibration positives)")
    p.add_argument("--warmup-hn-file", default=None,
                   help="v6-v2 warmup hard_neg JSONL (calibration negatives)")
    p.add_argument("--test-paraphrase", default=None,
                   help="v6-v2 test paraphrase JSONL")
    p.add_argument("--test-hn", default=None,
                   help="v6-v2 test hard_neg JSONL")
    p.add_argument("--test-novel", default=None,
                   help="v6-v2 test novel JSONL (no warmup overlap)")
    p.add_argument("--crag-dir", default="cache/crag_balanced")
    p.add_argument("--db-cache", default="cache/crag_enriched_local.pkl")
    p.add_argument("--warmup-file", default="cache/crag_warmup_gold.jsonl",
                   help="Gold warmup JSONL (used to populate caches)")
    p.add_argument("--capacity", type=int, default=200)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--threshold", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="openai_compat")
    p.add_argument("--model", default="gpt-4.1-mini")
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--out", default="results/exp_v7_main")
    p.add_argument("--systems", nargs="*", default=None,
                   help="Subset of systems to run. Choices: "
                        "gptcache_off gptcache_on vcache_static vcache_verified "
                        "gencache category_cache context_cache cortex krites "
                        "attrhc_off attrhc_static attrhc_adaptive "
                        "attrhc_adaptive_escalation attrhc_adaptive_path2 "
                        "attrhc_adaptive_v8 attrhc_adaptive_v5. "
                        "Default: all 16.")
    # Baseline-specific tunables (defaults from v6 main)
    p.add_argument("--gencache-prompt-sim", type=float, default=0.8)
    p.add_argument("--gencache-output-sim", type=float, default=0.75)
    p.add_argument("--judge-model", default="gpt-4.1-mini",
                   help="LLM model for Cortex/Krites judge (separate from answer LLM)")
    p.add_argument("--cortex-sim", type=float, default=0.9)
    p.add_argument("--krites-sigma-min", type=float, default=0.0)
    p.add_argument("--escalation-cos-min", type=float, default=0.85,
                   help="Lower bound of cos for selective LLM escalation (default 0.85)")
    p.add_argument("--escalation-cos-max", type=float, default=0.95,
                   help="Upper bound of cos for selective LLM escalation (default 0.95)")
    p.add_argument("--escalation-phi-attr-min", type=float, default=0.3,
                   help="Lower bound of phi_attr for selective LLM escalation (default 0.3)")
    p.add_argument("--escalation-phi-attr-max", type=float, default=0.6,
                   help="Upper bound of phi_attr for selective LLM escalation (default 0.6)")
    # Path 2: high-cos risk zone (cos >= path2-cos-min) — used by
    # attrhc_adaptive_path2. Different design from --escalation-* (no
    # phi_attr constraint, no upper bound on cos).
    p.add_argument("--path2-cos-min", type=float, default=0.93,
                   help="Lower bound of cos for Path 2 LLM escalation (default 0.93)")
    return p.parse_args()


def _load_warmup_pairs(path: str) -> list[tuple[str, str]]:
    """Load (question, gold_answer) pairs from warmup JSONL.

    Handles both schema variants:
      - {"question", "answer"}      (crag_warmup_gold.jsonl)
      - {"question", "answers": [...]} (crag_balanced/warmup.jsonl)
    """
    out: list[tuple[str, str]] = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            q = d.get("question", "")
            a_list = d.get("answers")
            if a_list:
                a = a_list[0]
            else:
                a = d.get("answer", "")
            if q and a:
                out.append((q, a))
    return out


def _load_warmup_set(
    originals_path: str,
    paraphrase_path: str | None = None,
    hard_neg_path: str | None = None,
) -> list[dict]:
    """Load warmup set as a list of typed entries.

    Each entry: {"qid", "question", "answer", "type", "src_qid", "priority"}
      - type: "original" | "paraphrase" | "hard_neg"
      - priority: "original" (high) | "derived" (low) — used by eviction policy
      - src_qid: parent original qid (for paraphrase / hard_neg)

    Schema variants accepted per file:
      - {"question", "answer"}  OR  {"question", "answers": [...]}  OR
        {"q", "a"}  (calibration_paras.jsonl / calibration_hn.jsonl)
        plus optional "qid", "type", "src_qid", "original_qid".
    """
    out: list[dict] = []

    def _load_one(path: str, type_label: str, priority: str) -> None:
        with open(path) as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                d = json.loads(line)
                # Accept {question, answer} and {q, a} schema variants.
                q = d.get("question") or d.get("q") or ""
                a_list = d.get("answers")
                if a_list:
                    a = a_list[0] if a_list else ""
                else:
                    a = d.get("answer") or d.get("a") or ""
                if not q or not a:
                    continue
                qid = d.get("qid", f"{type_label}_{i}")
                src_qid = d.get("src_qid") or d.get("original_qid") or ""
                out.append({
                    "qid": qid,
                    "question": q,
                    "answer": a,
                    "type": type_label,
                    "src_qid": src_qid,
                    "priority": priority,
                })

    # Originals first (priority='original'), then derived (priority='derived')
    _load_one(originals_path, "original", "original")
    if paraphrase_path:
        _load_one(paraphrase_path, "paraphrase", "derived")
    if hard_neg_path:
        _load_one(hard_neg_path, "hard_neg", "derived")

    return out


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out)
    ensure_dir(out_dir)

    # ── Load hn test set ───────────────────────────────────────────────────
    test_examples = load_hn_set(args.hn_set)
    log.info("Loaded %d high-cos hn test examples from %s",
             len(test_examples), args.hn_set)
    if test_examples:
        cosines = [ex.meta.get("cosine", 0.0) for ex in test_examples]
        log.info("  cosines: min=%.3f  median=%.3f  max=%.3f",
                 min(cosines), sorted(cosines)[len(cosines)//2], max(cosines))

    # ── v6-v2: extend test set with 3 strata (paraphrase + hn + novel) ──────
    v6v2_extra: list[QAExample] = []
    if args.test_paraphrase and Path(args.test_paraphrase).exists():
        v6v2_extra += load_v6v2_stratum(args.test_paraphrase, "paraphrase")
    if args.test_hn and Path(args.test_hn).exists():
        v6v2_extra += load_v6v2_stratum(args.test_hn, "hard_neg")
    if args.test_novel and Path(args.test_novel).exists():
        v6v2_extra += load_v6v2_stratum(args.test_novel, "novel")
    if v6v2_extra:
        # Concatenate and re-tag type in meta (the per-stratum evaluation
        # already keys on meta['type'])
        test_examples = test_examples + v6v2_extra
        log.info("v6-v2 strata: +%d (total=%d, by type=%s)",
                 len(v6v2_extra), len(test_examples),
                 dict(Counter(ex.meta.get("type", "?") for ex in test_examples)))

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

    dense_retriever = DenseRetriever(db=bundle.db, encoder=bundle.text_enc)
    gen_llm = bundle.pipeline.gen_llm
    attrhc_decomposer = RuleBasedDecomposer()

    # ── Load warmup pairs (gold) ───────────────────────────────────────────
    warmup_pairs = _load_warmup_pairs(args.warmup_file)
    log.info("Loaded %d gold warmup pairs from %s", len(warmup_pairs), args.warmup_file)
    warmup_with_gen = [
        # Build minimal QAExample list for _inject_warmup_attrhc (needs qid/question/answers/meta)
        # Use warmup_pairs in order
    ]
    # Need QAExample-like objects with qid for _inject_warmup_attrhc; re-read raw
    with open(args.warmup_file) as f:
        warmup_examples = [
            QAExample(
                qid=json.loads(l).get("qid", f"warmup_{i}"),
                question=json.loads(l)["question"],
                answers=json.loads(l).get("answers", [""]),
                meta={},
            )
            for i, l in enumerate(f) if l.strip()
        ]
    warmup_with_gen = [
        QAExample(qid=ex.qid, question=q, answers=[a], meta=ex.meta)
        for (q, a), ex in zip(warmup_pairs, warmup_examples) if a
    ]

    # ── Build caches (warmup-injected) ─────────────────────────────────────
    all_systems = [
        "gptcache_off", "gptcache_on",
        "vcache_static", "vcache_verified",
        "gencache", "category_cache", "context_cache", "cortex", "krites",
        "attrhc_off", "attrhc_static", "attrhc_adaptive",
        "attrhc_adaptive_escalation",
        "attrhc_adaptive_path2",
        "attrhc_adaptive_v8",
        "attrhc_adaptive_v5",
    ]
    active = set(args.systems) if args.systems else set(all_systems)
    log.info("Active systems: %s", sorted(active))

    # Judge LLM for Cortex + Krites (shared, separate from answer LLM)
    judge_llm = None
    if any(c in active for c in ("cortex", "krites")):
        from attrhc.llm.base import build_llm
        judge_llm_cfg = LLMConfig(
            backend=args.backend, model_id=args.judge_model,
            base_url=args.base_url, api_key_env=args.api_key_env, seed=args.seed,
        )
        judge_llm = build_llm(judge_llm_cfg)
        log.info("Judge LLM: %s (for Cortex/Krites)", args.judge_model)

    gptcache_inst: GPTCacheWrapper | None = None
    if "gptcache_on" in active or "gptcache_off" in active:
        gptcache_inst = GPTCacheWrapper(capacity=args.capacity, threshold=args.threshold)
    if "gptcache_on" in active:
        for q, a in warmup_pairs:
            if a:
                gptcache_inst.insert(q, a)
        log.info("GPTCache: %d warmup entries (threshold=%.2f)", gptcache_inst.size, args.threshold)

    vcache_static_inst: VCacheWrapper | None = None
    if "vcache_static" in active:
        vcache_static_inst = VCacheWrapper(
            capacity=args.capacity, policy="static",
            threshold=args.threshold, model_name=args.text_model,
        )
        for q, a in warmup_pairs:
            if a:
                vcache_static_inst.insert(q, a)
        log.info("vCache static: %d warmup entries", vcache_static_inst.size)

    vcache_verified_inst: VCacheWrapper | None = None
    if "vcache_verified" in active:
        vcache_verified_inst = VCacheWrapper(
            capacity=args.capacity, policy="verified",
            delta=0.02, model_name=args.text_model,
        )
        for q, a in warmup_pairs:
            if a:
                vcache_verified_inst.insert(q, a)
        log.info("vCache verified: %d warmup entries", vcache_verified_inst.size)

    gencache_inst: GenCacheWrapper | None = None
    if "gencache" in active:
        log.info("Building GenCache (prompt_sim=%.2f, output_sim=%.2f) ...",
                 args.gencache_prompt_sim, args.gencache_output_sim)
        gencache_inst = GenCacheWrapper(
            capacity=args.capacity,
            prompt_sim=args.gencache_prompt_sim,
            output_sim=args.gencache_output_sim,
        )
        for q, a in warmup_pairs:
            if a:
                gencache_inst.insert(q, a)
        log.info("GenCache: %d entries in %d clusters",
                 gencache_inst.size, gencache_inst._db.n_clusters)

    category_cache_inst: CategoryCacheWrapper | None = None
    if "category_cache" in active:
        category_cache_inst = CategoryCacheWrapper(
            capacity=args.capacity, threshold=args.threshold,
        )
        for (q, a), ex in zip(warmup_pairs, warmup_examples):
            if a:
                domain = ex.meta.get("domain", "default")
                category_cache_inst.insert(q, a, category=domain)
        log.info("CategoryCache: %d warmup entries", category_cache_inst.size)

    context_cache_inst: ContextCacheWrapper | None = None
    if "context_cache" in active:
        context_cache_inst = ContextCacheWrapper(
            capacity=args.capacity, threshold=args.threshold,
        )
        for q, a in warmup_pairs:
            if a:
                context_cache_inst.insert(q, a)
        log.info("ContextCache: %d warmup entries (threshold=%.2f)",
                 context_cache_inst.size, args.threshold)

    cortex_inst: CortexWrapper | None = None
    if "cortex" in active:
        cortex_inst = CortexWrapper(
            capacity=args.capacity,
            sim_threshold=args.cortex_sim,
            judge_llm=judge_llm,
        )
        for q, a in warmup_pairs:
            if a:
                cortex_inst.insert(q, a)
        log.info("Cortex: %d warmup entries (sim_threshold=%.2f)",
                 cortex_inst.size, args.cortex_sim)

    krites_inst: KritesWrapper | None = None
    if "krites" in active:
        krites_inst = KritesWrapper(
            capacity=args.capacity,
            threshold=args.threshold,
            sigma_min=args.krites_sigma_min,
        )
        for q, a in warmup_pairs:
            if a:
                krites_inst.insert_static(q, a)
        log.info("Krites: %d static warmup entries (threshold=%.2f, σ_min=%.2f)",
                 len(krites_inst._static), args.threshold, args.krites_sigma_min)

    attrhc_cache: AttrHC | None = None
    if "attrhc_static" in active or "attrhc_adaptive" in active:
        attrhc_cache = AttrHC(max_capacity=args.capacity)
        n_inj = _inject_warmup_attrhc(
            attrhc_cache, attrhc_decomposer, bundle.text_enc, warmup_with_gen,
        )
        log.info("AttrHC shared cache: %d warmup entries injected", n_inj)

    # ── Run systems ────────────────────────────────────────────────────────
    summary: dict[str, dict] = {}

    if "gptcache_off" in active:
        log.info("=== gptcache_off (no cache baseline) ===")
        runner = GPTCacheRunner(dense_retriever, gen_llm, cache=None, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_gptcache, runner, test_examples,
                                          "gptcache_off", out_dir)
        summary["gptcache_off"] = agg
        _print_summary_crag("gptcache_off", agg)

    if "gptcache_on" in active:
        log.info("=== gptcache_on (cosine only, NO hard gate) ===")
        runner = GPTCacheRunner(dense_retriever, gen_llm, cache=gptcache_inst, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_gptcache, runner, test_examples,
                                          "gptcache_on", out_dir)
        summary["gptcache_on"] = agg
        _print_summary_crag("gptcache_on", agg)

    if "vcache_static" in active:
        log.info("=== vcache_static ===")
        runner = VCacheStaticRunner(dense_retriever, gen_llm,
                                    cache=vcache_static_inst, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_vcache, runner, test_examples,
                                          "vcache_static", out_dir)
        summary["vcache_static"] = agg
        _print_summary_crag("vcache_static", agg)

    if "vcache_verified" in active:
        log.info("=== vcache_verified ===")
        runner = VCacheVerifiedRunner(dense_retriever, gen_llm,
                                      cache=vcache_verified_inst, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_vcache_verified, runner, test_examples,
                                          "vcache_verified", out_dir)
        summary["vcache_verified"] = agg
        _print_summary_crag("vcache_verified", agg)

    if "attrhc_off" in active:
        log.info("=== attrhc_off (no cache, Skyline RAG only) ===")
        runner = AttrHCOffRunner(
            pipeline=bundle.pipeline, decomposer=attrhc_decomposer, top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(evaluate_attrhc, runner, test_examples,
                                          "attrhc_off", out_dir)
        summary["attrhc_off"] = agg
        _print_summary_crag("attrhc_off", agg)

    if "attrhc_static" in active:
        log.info("=== attrhc_static (cosine + Pareto hard gate) ===")
        runner = AttrHCStaticRunner(
            bundle.retriever, gen_llm,
            cache=attrhc_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            cosine_threshold=args.threshold,
            top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(evaluate_attrhc, runner, test_examples,
                                          "attrhc_static", out_dir)
        summary["attrhc_static"] = agg
        _print_summary_crag("attrhc_static", agg)

    if "attrhc_adaptive" in active:
        log.info("=== attrhc_adaptive (cosine + Pareto + AEJ) ===")
        adaptive_cache = AttrHC(max_capacity=args.capacity)
        # v6-v2: if calibration files are provided, use the new helper that
        # injects 1983 warmup entries AND feeds per-entry observations to the
        # learner.  Falls back to the original simple inject if files are
        # missing.
        v6v2_learner = None
        v6v2_qid_to_eid = None
        if args.warmup_paraphrase_file and args.warmup_hn_file \
                and Path(args.warmup_paraphrase_file).exists() \
                and Path(args.warmup_hn_file).exists():
            log.info("v6-v2 calibration path: loading warmup set with paraphrases + hn")
            v6v2_warmup = _load_warmup_set(
                args.warmup_file,
                paraphrase_path=args.warmup_paraphrase_file,
                hard_neg_path=args.warmup_hn_file,
            )
            log.info("v6-v2 warmup set: %d entries (200 orig + paraphrases + hn)", len(v6v2_warmup))
            v6v2_learner = PerEntryOnlineLearner(delta=0.05)
            v6v2_qid_to_eid = _inject_warmup_with_calibration(
                adaptive_cache, attrhc_decomposer, bundle.text_enc,
                v6v2_warmup, v6v2_learner,
            )
            stats = v6v2_learner.stats(adaptive_cache)
            log.info("v6-v2 learner: entries_with_data=%d, entries_fitted=%d, "
                     "pop_threshold=%.3f, has_pop_model=%s",
                     stats["entries_with_data"], stats["entries_fitted"],
                     stats["population_threshold"], stats["has_pop_model"])
        else:
            n_inj = _inject_warmup_attrhc(
                adaptive_cache, attrhc_decomposer, bundle.text_enc, warmup_with_gen,
            )
            log.info("AttrHC-adaptive: %d warmup entries injected (fresh cache, "
                     "no calibration)", n_inj)
        runner = AttrHCAdaptiveRunner(
            bundle.retriever, gen_llm,
            cache=adaptive_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            fallback_threshold=args.threshold,
            top_k=args.top_k,
            learner=v6v2_learner,
            qid_to_entry_id=v6v2_qid_to_eid,
        )
        rows, agg = _run_with_checkpoint(evaluate_attrhc, runner, test_examples,
                                          "attrhc_adaptive", out_dir)
        summary["attrhc_adaptive"] = agg
        _print_summary_crag("attrhc_adaptive", agg)

    if "attrhc_adaptive_escalation" in active:
        log.info("=== attrhc_adaptive_escalation "
                 "(cosine + Pareto + AEJ + selective LLM) ===")
        escalation_cache = AttrHC(max_capacity=args.capacity)
        # v6-v2: if calibration files are provided, use the same warmup-loading
        # helper as attrhc_adaptive (so learner statistics are comparable).
        # Falls back to the original simple inject if files are missing.
        v6v2_learner_esc = None
        v6v2_qid_to_eid_esc = None
        if args.warmup_paraphrase_file and args.warmup_hn_file \
                and Path(args.warmup_paraphrase_file).exists() \
                and Path(args.warmup_hn_file).exists():
            log.info("v6-v2 calibration path (escalation): loading warmup set "
                     "with paraphrases + hn")
            v6v2_warmup_esc = _load_warmup_set(
                args.warmup_file,
                paraphrase_path=args.warmup_paraphrase_file,
                hard_neg_path=args.warmup_hn_file,
            )
            log.info("v6-v2 warmup set (esc): %d entries "
                     "(200 orig + paraphrases + hn)", len(v6v2_warmup_esc))
            v6v2_learner_esc = PerEntryOnlineLearner(delta=0.05)
            v6v2_qid_to_eid_esc = _inject_warmup_with_calibration(
                escalation_cache, attrhc_decomposer, bundle.text_enc,
                v6v2_warmup_esc, v6v2_learner_esc,
            )
        else:
            n_inj_esc = _inject_warmup_attrhc(
                escalation_cache, attrhc_decomposer, bundle.text_enc, warmup_with_gen,
            )
            log.info("AttrHC-escalation: %d warmup entries injected (fresh cache, "
                     "no calibration)", n_inj_esc)
        # Build SelectiveLLMVerifier: AEJVerifier first, escalate to LLM only
        # when features sit in the configurable borderline zone. The judge_llm
        # is the same shared LLM Cortex/Krites use (or fall back to gen_llm).
        from attrhc.verifier import AEJVerifier, LLMJudgeVerifier, SelectiveLLMVerifier
        aej_v = AEJVerifier()
        llm_v = LLMJudgeVerifier(llm=judge_llm if judge_llm is not None else gen_llm)
        selective_v = SelectiveLLMVerifier(
            primary=aej_v,
            secondary=llm_v,
            cos_min=args.escalation_cos_min,
            cos_max=args.escalation_cos_max,
            phi_attr_min=args.escalation_phi_attr_min,
            phi_attr_max=args.escalation_phi_attr_max,
        )
        log.info("Selective LLM escalation zone: cos∈[%.2f, %.2f], "
                 "phi_attr∈[%.2f, %.2f]",
                 args.escalation_cos_min, args.escalation_cos_max,
                 args.escalation_phi_attr_min, args.escalation_phi_attr_max)
        runner = AttrHCAdaptiveRunner(
            bundle.retriever, gen_llm,
            cache=escalation_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            fallback_threshold=args.threshold,
            top_k=args.top_k,
            learner=v6v2_learner_esc,
            qid_to_entry_id=v6v2_qid_to_eid_esc,
            custom_verifier=selective_v,
        )
        rows, agg = _run_with_checkpoint(evaluate_attrhc, runner, test_examples,
                                          "attrhc_adaptive_escalation", out_dir)
        summary["attrhc_adaptive_escalation"] = agg
        _print_summary_crag("attrhc_adaptive_escalation", agg)
        log.info("Selective LLM escalation stats: %d LLM calls, "
                 "%d AEJ-accepts-skipped in borderline",
                 selective_v.llm_call_count, selective_v.llm_skip_count)

    if "attrhc_adaptive_path2" in active:
        log.info("=== attrhc_adaptive_path2 "
                 "(cosine + Pareto + AEJ + Path 2 LLM on high-cos risk) ===")
        path2_cache = AttrHC(max_capacity=args.capacity)
        v6v2_learner_path2 = None
        v6v2_qid_to_eid_path2 = None
        if args.warmup_paraphrase_file and args.warmup_hn_file \
                and Path(args.warmup_paraphrase_file).exists() \
                and Path(args.warmup_hn_file).exists():
            log.info("v6-v2 calibration path (path2): loading warmup set "
                     "with paraphrases + hn")
            v6v2_warmup_path2 = _load_warmup_set(
                args.warmup_file,
                paraphrase_path=args.warmup_paraphrase_file,
                hard_neg_path=args.warmup_hn_file,
            )
            log.info("v6-v2 warmup set (path2): %d entries",
                     len(v6v2_warmup_path2))
            v6v2_learner_path2 = PerEntryOnlineLearner(delta=0.05)
            v6v2_qid_to_eid_path2 = _inject_warmup_with_calibration(
                path2_cache, attrhc_decomposer, bundle.text_enc,
                v6v2_warmup_path2, v6v2_learner_path2,
            )
        else:
            n_inj_p2 = _inject_warmup_attrhc(
                path2_cache, attrhc_decomposer, bundle.text_enc, warmup_with_gen,
            )
            log.info("AttrHC-path2: %d warmup entries injected (fresh cache, "
                     "no calibration)", n_inj_p2)
        # Build Path 2 SelectiveLLMVerifier: AEJ first, escalate to LLM only
        # on cos >= path2-cos-min. No phi_attr constraint, no upper bound
        # on cos. The LLM verdict GATES the served answer (real intervention,
        # not counterfactual): if the LLM also rejects, fall through to
        # the MISS path via _serve_miss.
        from attrhc.verifier import AEJVerifier, LLMJudgeVerifier, SelectiveLLMVerifier
        aej_v2 = AEJVerifier()
        llm_v2 = LLMJudgeVerifier(llm=judge_llm if judge_llm is not None else gen_llm)
        path2_v = SelectiveLLMVerifier(
            primary=aej_v2,
            secondary=llm_v2,
            cos_min=args.path2_cos_min,
            cos_max=2.0,                # no upper bound
            phi_attr_min=-1.0,          # no phi_attr constraint
            phi_attr_max=2.0,
        )
        log.info("Path 2 LLM risk zone: cos >= %.2f (no phi_attr constraint)",
                 args.path2_cos_min)
        runner = AttrHCAdaptiveRunner(
            bundle.retriever, gen_llm,
            cache=path2_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            fallback_threshold=args.threshold,
            top_k=args.top_k,
            learner=v6v2_learner_path2,
            qid_to_entry_id=v6v2_qid_to_eid_path2,
            custom_verifier=path2_v,
        )
        rows, agg = _run_with_checkpoint(evaluate_attrhc, runner, test_examples,
                                          "attrhc_adaptive_path2", out_dir)
        summary["attrhc_adaptive_path2"] = agg
        _print_summary_crag("attrhc_adaptive_path2", agg)
        log.info("Path 2 LLM escalation stats: %d LLM calls, "
                 "%d AEJ-accepts-skipped in risk zone",
                 path2_v.llm_call_count, path2_v.llm_skip_count)

    if "attrhc_adaptive_v8" in active:
        log.info("=== attrhc_adaptive_v8 (per-signal stacking EXPLORE/EXPLOIT) ===")
        v8_cache = AttrHC(max_capacity=args.capacity)
        v8_learner = PerEntryOnlineLearnerV8(delta=0.05)
        if (args.warmup_paraphrase_file and args.warmup_hn_file
                and Path(args.warmup_paraphrase_file).exists()
                and Path(args.warmup_hn_file).exists()):
            log.info("v8: loading warmup set with paraphrases + hn")
            v8_warmup_set = _load_warmup_set(
                args.warmup_file,
                paraphrase_path=args.warmup_paraphrase_file,
                hard_neg_path=args.warmup_hn_file,
            )
            log.info("v8 warmup set: %d entries", len(v8_warmup_set))
            _inject_warmup_with_calibration_v8(
                v8_cache, attrhc_decomposer, bundle.text_enc,
                v8_warmup_set, v8_learner,
            )
            st = v8_learner.stats(v8_cache)
            log.info("v8 learner after warmup: entries_with_data=%d, entries_fitted=%d",
                     st["entries_with_data"], st["entries_fitted"])
        else:
            n_inj = _inject_warmup_attrhc(
                v8_cache, attrhc_decomposer, bundle.text_enc, warmup_with_gen,
            )
            log.info("v8: %d warmup entries injected (no calibration)", n_inj)
        runner_v8 = AttrHCAdaptiveV8Runner(
            bundle.retriever, gen_llm,
            cache=v8_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            fallback_threshold=args.threshold,
            top_k=args.top_k,
            learner=v8_learner,
        )
        rows_v8, agg_v8 = _run_with_checkpoint(
            evaluate_attrhc_v8, runner_v8, test_examples, "attrhc_adaptive_v8", out_dir,
        )
        summary["attrhc_adaptive_v8"] = agg_v8
        _print_summary_crag("attrhc_adaptive_v8", agg_v8)
        log.info("v8 action stats: exploit=%d, explore_accept=%d, explore_reject=%d, miss=%d",
                 runner_v8.n_exploit, runner_v8.n_explore_accept,
                 runner_v8.n_explore_reject, runner_v8.n_miss)

    if "attrhc_adaptive_v5" in active:
        log.info("=== attrhc_adaptive_v5 (closed-form τ(e,q) threshold) ===")
        v5_cache = AttrHC(max_capacity=args.capacity)
        n_inj = _inject_warmup_attrhc(
            v5_cache, attrhc_decomposer, bundle.text_enc, warmup_with_gen,
        )
        log.info("v5: %d warmup entries injected", n_inj)
        runner_v5 = AttrHCAdaptiveV5Runner(
            bundle.retriever, gen_llm,
            cache=v5_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            top_k=args.top_k,
        )
        rows_v5, agg_v5 = _run_with_checkpoint(
            evaluate_attrhc_v5, runner_v5, test_examples, "attrhc_adaptive_v5", out_dir,
        )
        summary["attrhc_adaptive_v5"] = agg_v5
        _print_summary_crag("attrhc_adaptive_v5", agg_v5)

    if "gencache" in active:
        log.info("=== gencache (clustered generation cache) ===")
        runner = GenCacheRunner(dense_retriever, gen_llm,
                                cache=gencache_inst, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_gencache, runner, test_examples,
                                          "gencache", out_dir)
        summary["gencache"] = agg
        _print_summary_crag("gencache", agg)

    if "category_cache" in active:
        log.info("=== category_cache (per-domain cosine cache) ===")
        runner = CategoryCacheRunner(dense_retriever, gen_llm,
                                     cache=category_cache_inst, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_category_cache, runner, test_examples,
                                          "category_cache", out_dir)
        summary["category_cache"] = agg
        _print_summary_crag("category_cache", agg)

    if "context_cache" in active:
        log.info("=== context_cache (cosine + RAG-context overlap) ===")
        runner = ContextCacheRunner(dense_retriever, gen_llm,
                                    cache=context_cache_inst, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_context_cache, runner, test_examples,
                                          "context_cache", out_dir)
        summary["context_cache"] = agg
        _print_summary_crag("context_cache", agg)

    if "cortex" in active:
        log.info("=== cortex (cosine + LLM judge) ===")
        runner = CortexRunner(dense_retriever, gen_llm,
                              cache=cortex_inst, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_cortex, runner, test_examples,
                                          "cortex", out_dir)
        summary["cortex"] = agg
        _print_summary_crag("cortex", agg)

    if "krites" in active:
        log.info("=== krites (K-means + LLM judge) ===")
        runner = KritesRunner(dense_retriever, gen_llm, cache=krites_inst,
                              judge_llm=judge_llm, top_k=args.top_k)
        rows, agg = _run_with_checkpoint(evaluate_krites, runner, test_examples,
                                          "krites", out_dir)
        summary["krites"] = agg
        _print_summary_crag("krites", agg)

    # ── Save summary ───────────────────────────────────────────────────────
    # Compute cross-system comparison
    summary["_meta"] = {
        "n_hn_test": len(test_examples),
        "capacity": args.capacity,
        "threshold": args.threshold,
        "hn_cosines": {
            "min": min(ex.meta.get("cosine", 0.0) for ex in test_examples) if test_examples else 0,
            "median": sorted(ex.meta.get("cosine", 0.0) for ex in test_examples)[len(test_examples)//2] if test_examples else 0,
            "max": max(ex.meta.get("cosine", 0.0) for ex in test_examples) if test_examples else 0,
        },
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log.info("Summary saved → %s", summary_path)

    # Pretty-print comparison table (stratum-aware primary metric).
    # For v7 main's high_cos_hn stratum: PRIMARY = FP rate (cache wrongly-HIT rate).
    # F1 is shown for reference but is NOT a cache metric on this stratum
    # (it's confounded with RAG/LLM/answer-construction quality).
    log.info("\n=== Cross-system comparison on v7 main high_cos_hn (n=%d) ===",
             len(test_examples))
    log.info("(PRIMARY metric = FP rate: how often cache wrongly serves an hn)")
    log.info("%-22s %5s %5s %5s %6s",
             "system", "FP*", "hit", "F1", "llm")
    log.info("-" * 55)
    f1_nocache = summary.get("gptcache_off", {}).get("f1", 0.0)
    f1_attrhc_off = summary.get("attrhc_off", {}).get("f1", 0.0)
    fp_attrhc_static = summary.get("attrhc_static", {}).get("false_positive_rate", 0.0)
    fp_attrhc_adaptive = summary.get("attrhc_adaptive", {}).get("false_positive_rate", 0.0)
    for cfg in all_systems:
        if cfg in summary:
            agg = summary[cfg]
            log.info("%-22s %5.3f %5.3f %6.3f %5d",
                     cfg,
                     agg["false_positive_rate"],
                     agg["cache_hit_rate"],
                     agg["f1"],
                     agg.get("llm_calls", 0))
    log.info("\n(no-cache F1 floor: gptcache_off=%.3f  attrhc_off=%.3f)",
             f1_nocache, f1_attrhc_off)
    log.info("(AttrHC systems: static FP=%.3f  adaptive FP=%.3f → diff=%.4f)",
             fp_attrhc_static, fp_attrhc_adaptive,
             fp_attrhc_adaptive - fp_attrhc_static)


if __name__ == "__main__":
    sys.exit(main())
