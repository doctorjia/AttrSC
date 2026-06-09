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
from pathlib import Path

from attrhc.cache import AttrHC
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
    evaluate_attrhc,
    evaluate_category_cache,
    evaluate_context_cache,
    evaluate_cortex,
    evaluate_gencache,
    evaluate_gptcache,
    evaluate_krites,
    evaluate_vcache,
    evaluate_vcache_verified,
)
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


def load_stratum(path: str, type_label: str, *, limit: int | None = None,
                 sort_by_cos: bool = False, type_filter: str | None = None) -> list[QAExample]:
    """Load one test stratum (paraphrase / hn / novel) from a JSONL.

    Schema-tolerant: accepts {"question", "answer"} or {"question", "answers": [...]}
    with optional meta fields. Sets meta["type"] = type_label for downstream
    by_type aggregation.

    Args:
      path: JSONL file
      type_label: "paraphrase" | "hard_neg" | "novel" (sets meta["type"])
      limit: cap on number of entries returned (None = all)
      sort_by_cos: if True, sort by meta.cosine descending (for hn)
      type_filter: if set, only include rows whose d["type"] == type_filter
        (used when loading from a mixed file like test_no_para.jsonl which
        contains both novel and typed_hard_neg)
    """
    out: list[QAExample] = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            # type_filter check BEFORE building QAExample (avoid wasted work)
            if type_filter is not None and d.get("type") != type_filter:
                continue
            q = d.get("question", "")
            a_list = d.get("answers")
            a = a_list[0] if a_list else d.get("answer", "")
            if not q:
                continue
            # src_qid / original_qid (for type=paraphrase or hn, linking back)
            src_qid = d.get("src_qid") or d.get("original_qid") or ""
            out.append(QAExample(
                qid=d.get("qid", f"{type_label}_{len(out)}"),
                question=q,
                answers=[a] if a else [],
                meta={
                    "type": type_label,
                    "src_qid": src_qid,
                    "cosine": d.get("cosine", 0.0),
                    **d.get("meta", {}),
                },
            ))
    if sort_by_cos and out:
        out.sort(key=lambda ex: ex.meta.get("cosine", 0.0), reverse=True)
    if limit is not None:
        out = out[:limit]
    return out


def load_test_set_3stratum(
    paraphrase_path: str | None,
    hn_path: str | None,
    novel_path: str | None,
    *,
    n_paraphrase: int = 400,
    n_hn: int = 200,
    n_novel: int = 200,
) -> list[QAExample]:
    """Load 3-stratum test set for v6 main v2.

    Each stratum is optional (None to skip). Returns concatenated list with
    meta["type"] set to the stratum. By default, sizes are locked to the
    plan (400/200/200) but can be overridden for dry-runs with smaller sets.

    NOTE: when a file contains mixed types (e.g. test_no_para.jsonl has both
    novel and typed_hard_neg), we filter by d["type"] to avoid contamination.
    For pure-type files (paraphrases.jsonl, v7_test.jsonl) no filter is needed.
    """
    out: list[QAExample] = []
    if paraphrase_path:
        # paraphrases.jsonl is pure-paraphrase; no filter needed
        out.extend(load_stratum(paraphrase_path, "paraphrase", limit=n_paraphrase))
    if hn_path:
        # v7_test.jsonl has type=high_cos_hn mixed with non-hn — filter
        out.extend(load_stratum(hn_path, "hard_neg", limit=n_hn,
                                sort_by_cos=True, type_filter="high_cos_hn"))
    if novel_path:
        # test_no_para.jsonl has type=novel + type=typed_hard_neg — filter
        out.extend(load_stratum(novel_path, "novel", limit=n_novel,
                                type_filter="novel"))
    return out


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v7 main high-cos hn evaluation")
    p.add_argument("--hn-set", default="cache/crag_balanced/v7_test.jsonl",
                   help="[DEPRECATED single-file mode] High-cos hn JSONL. "
                        "Use --test-hn + --test-paraphrase + --test-novel for v6-v2.")
    p.add_argument("--test-paraphrase", default=None,
                   help="v6-v2 3-stratum test: paraphrase JSONL path. "
                        "If unset, single --hn-set mode is used.")
    p.add_argument("--test-hn", default=None,
                   help="v6-v2 3-stratum test: hard_neg JSONL path.")
    p.add_argument("--test-novel", default=None,
                   help="v6-v2 3-stratum test: novel JSONL path.")
    p.add_argument("--n-paraphrase", type=int, default=400,
                   help="Max paraphrase stratum size (default 400 per plan).")
    p.add_argument("--n-hn", type=int, default=200,
                   help="Max hn stratum size (default 200 per plan).")
    p.add_argument("--n-novel", type=int, default=200,
                   help="Max novel stratum size (default 200 per plan).")
    p.add_argument("--crag-dir", default="cache/crag_balanced")
    p.add_argument("--db-cache", default="cache/crag_enriched_local.pkl")
    p.add_argument("--warmup-file", default="cache/crag_warmup_gold.jsonl",
                   help="Gold warmup JSONL (used to populate caches)")
    p.add_argument("--warmup-paraphrase-file", default=None,
                   help="Optional paraphrase JSONL (10/warmup, calibration feed). "
                        "If set, paraphrase entries are also injected into caches.")
    p.add_argument("--warmup-hn-file", default=None,
                   help="Optional hard-neg JSONL (2/warmup, calibration feed). "
                        "If set, hn entries are also injected into caches.")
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
                        "attrhc_off attrhc_static attrhc_adaptive. "
                        "Default: all 12.")
    # Baseline-specific tunables (defaults from v6 main)
    p.add_argument("--gencache-prompt-sim", type=float, default=0.8)
    p.add_argument("--gencache-output-sim", type=float, default=0.75)
    p.add_argument("--judge-model", default="gpt-4.1-mini",
                   help="LLM model for Cortex/Krites judge (separate from answer LLM)")
    p.add_argument("--cortex-sim", type=float, default=0.9)
    p.add_argument("--krites-sigma-min", type=float, default=0.0)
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
        {"qid", "question", "answers"/"answer", "type"?, "src_qid"?, "original_qid"?}
    """
    out: list[dict] = []

    def _load_one(path: str, type_label: str, priority: str) -> None:
        with open(path) as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                d = json.loads(line)
                # Accept both {question, answer} and {q, a} schema variants.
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


def _inject_warmup_attrhc_typed(
    cache: AttrHC,
    decomposer: RuleBasedDecomposer,
    text_enc,
    warmup_set: list[dict],
) -> int:
    """v7-main typed warmup inject — accepts (qid, question, answer, type, priority).

    Unlike the legacy _inject_warmup_attrhc (which only does QAExample), this:
      - reads `priority` from each entry ('original' | 'derived') and stamps it
        on the CacheEntry so eviction can prefer to drop 'derived'
      - iterates over the full warmup_set in order (originals first, then
        paraphrase, then hard_neg)
      - original entries use confidence=0.9 (gold), paraphrase use 0.85,
        hard_neg use 0.5
    """
    from experiments.exp_msmarco_balanced import _build_attrhc_entry

    confidence_by_type = {
        "original": 0.9,
        "paraphrase": 0.85,
        "hard_neg": 0.5,
    }
    injected = 0
    for e in warmup_set:
        q = e.get("question", "")
        a = e.get("answer", "")
        if not q or not a:
            continue
        try:
            decomp = decomposer(q)
            q_emb = text_enc.encode([q])[0].astype("float32")
            entry = _build_attrhc_entry(
                q, a, q_emb, decomp, text_enc,
                confidence=confidence_by_type.get(e["type"], 0.7),
            )
            entry.priority = e.get("priority", "derived")
            cache.insert(entry)
            injected += 1
        except Exception as exc:
            log.warning("attrhc typed warmup inject failed for %s: %s", e.get("qid"), exc)
    return injected


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out)
    ensure_dir(out_dir)

    # ── Load test set (v6-v2 3-stratum OR legacy single hn-set) ───────────
    if args.test_paraphrase or args.test_hn or args.test_novel:
        # v6-v2 mode: 3 strata
        test_examples = load_test_set_3stratum(
            args.test_paraphrase, args.test_hn, args.test_novel,
            n_paraphrase=args.n_paraphrase,
            n_hn=args.n_hn,
            n_novel=args.n_novel,
        )
        by_type = {}
        for ex in test_examples:
            t = ex.meta.get("type", "unknown")
            by_type.setdefault(t, 0)
            by_type[t] += 1
        log.info("Loaded v6-v2 3-stratum test set: %s = %d total",
                 ", ".join(f"{k}={v}" for k, v in sorted(by_type.items())),
                 len(test_examples))
    else:
        # Legacy single hn-set mode (v7 main backward-compat)
        test_examples = load_hn_set(args.hn_set)
        log.info("Loaded %d high-cos hn test examples from %s",
                 len(test_examples), args.hn_set)
    if test_examples:
        cosines = [ex.meta.get("cosine", 0.0) for ex in test_examples
                   if ex.meta.get("cosine", 0.0) > 0]
        if cosines:
            log.info("  cosines (where present): min=%.3f  median=%.3f  max=%.3f",
                     min(cosines),
                     sorted(cosines)[len(cosines)//2],
                     max(cosines))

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

    # ── Load warmup set (gold originals + optional paraphrase/hn) ──────────
    # v6 mode: only originals, behave as (q, a) tuples
    # v6-v2 mode: also include paraphrase/hn (10+2 per warmup) for calibration
    if args.warmup_paraphrase_file or args.warmup_hn_file:
        warmup_set = _load_warmup_set(
            args.warmup_file,
            paraphrase_path=args.warmup_paraphrase_file,
            hard_neg_path=args.warmup_hn_file,
        )
        n_orig = sum(1 for e in warmup_set if e["type"] == "original")
        n_para = sum(1 for e in warmup_set if e["type"] == "paraphrase")
        n_hn = sum(1 for e in warmup_set if e["type"] == "hard_neg")
        log.info(
            "Loaded warmup set: %d originals + %d paraphrase + %d hard_neg = %d total (cap=%d)",
            n_orig, n_para, n_hn, len(warmup_set), args.capacity,
        )
        # Backward-compat aliases for legacy (q, a) consumers
        warmup_pairs = [(e["question"], e["answer"]) for e in warmup_set if e["type"] == "original"]
        warmup_examples = [
            QAExample(qid=e["qid"], question=e["question"], answers=[e["answer"]], meta={})
            for e in warmup_set if e["type"] == "original"
        ]
        warmup_with_gen = warmup_examples
    else:
        # Legacy v6: only originals
        warmup_pairs = _load_warmup_pairs(args.warmup_file)
        log.info("Loaded %d gold warmup pairs from %s", len(warmup_pairs), args.warmup_file)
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
        # Synthesize warmup_set with all-original entries for uniform loop
        warmup_set = [
            {
                "qid": ex.qid, "question": q, "answer": a,
                "type": "original", "src_qid": ex.qid, "priority": "original",
            }
            for (q, a), ex in zip(warmup_pairs, warmup_with_gen) if a
        ]

    # ── Build caches (warmup-injected) ─────────────────────────────────────
    all_systems = [
        "gptcache_off", "gptcache_on",
        "vcache_static", "vcache_verified",
        "gencache", "category_cache", "context_cache", "cortex", "krites",
        "attrhc_off", "attrhc_static", "attrhc_adaptive",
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
        for e in warmup_set:
            if e["answer"]:
                gptcache_inst.insert(e["question"], e["answer"])
        log.info("GPTCache: %d warmup entries (threshold=%.2f)", gptcache_inst.size, args.threshold)

    vcache_static_inst: VCacheWrapper | None = None
    if "vcache_static" in active:
        vcache_static_inst = VCacheWrapper(
            capacity=args.capacity, policy="static",
            threshold=args.threshold, model_name=args.text_model,
        )
        for e in warmup_set:
            if e["answer"]:
                vcache_static_inst.insert(e["question"], e["answer"])
        log.info("vCache static: %d warmup entries", vcache_static_inst.size)

    vcache_verified_inst: VCacheWrapper | None = None
    if "vcache_verified" in active:
        vcache_verified_inst = VCacheWrapper(
            capacity=args.capacity, policy="verified",
            delta=0.02, model_name=args.text_model,
        )
        for e in warmup_set:
            if e["answer"]:
                vcache_verified_inst.insert(e["question"], e["answer"])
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
        for e in warmup_set:
            if e["answer"]:
                gencache_inst.insert(e["question"], e["answer"])
        log.info("GenCache: %d entries in %d clusters",
                 gencache_inst.size, gencache_inst._db.n_clusters)

    category_cache_inst: CategoryCacheWrapper | None = None
    if "category_cache" in active:
        category_cache_inst = CategoryCacheWrapper(
            capacity=args.capacity, threshold=args.threshold,
        )
        for e in warmup_set:
            if not e["answer"]:
                continue
            # Domain comes from the original (type='paraphrase'/'hard_neg' has
            # empty meta); for derived entries we look up the parent original.
            ex_for_domain = next(
                (ex for ex in warmup_examples if ex.qid == e["qid"] and e["type"] == "original"),
                None,
            )
            if ex_for_domain is None and e["type"] in ("paraphrase", "hard_neg"):
                ex_for_domain = next(
                    (ex for ex in warmup_examples if ex.qid == e["src_qid"]),
                    None,
                )
            domain = (ex_for_domain.meta.get("domain", "default") if ex_for_domain else "default")
            category_cache_inst.insert(e["question"], e["answer"], category=domain)
        log.info("CategoryCache: %d warmup entries", category_cache_inst.size)

    context_cache_inst: ContextCacheWrapper | None = None
    if "context_cache" in active:
        context_cache_inst = ContextCacheWrapper(
            capacity=args.capacity, threshold=args.threshold,
        )
        for e in warmup_set:
            if e["answer"]:
                context_cache_inst.insert(e["question"], e["answer"])
        log.info("ContextCache: %d warmup entries (threshold=%.2f)",
                 context_cache_inst.size, args.threshold)

    cortex_inst: CortexWrapper | None = None
    if "cortex" in active:
        cortex_inst = CortexWrapper(
            capacity=args.capacity,
            sim_threshold=args.cortex_sim,
            judge_llm=judge_llm,
        )
        for e in warmup_set:
            if e["answer"]:
                cortex_inst.insert(e["question"], e["answer"])
        log.info("Cortex: %d warmup entries (sim_threshold=%.2f)",
                 cortex_inst.size, args.cortex_sim)

    krites_inst: KritesWrapper | None = None
    if "krites" in active:
        krites_inst = KritesWrapper(
            capacity=args.capacity,
            threshold=args.threshold,
            sigma_min=args.krites_sigma_min,
        )
        for e in warmup_set:
            if e["answer"]:
                krites_inst.insert_static(e["question"], e["answer"])
        log.info("Krites: %d static warmup entries (threshold=%.2f, σ_min=%.2f)",
                 len(krites_inst._static), args.threshold, args.krites_sigma_min)

    attrhc_cache: AttrHC | None = None
    if "attrhc_static" in active or "attrhc_adaptive" in active:
        attrhc_cache = AttrHC(max_capacity=args.capacity)
        # Inject originals + derived (paraphrase/hn) with priority hint.
        # Priority biases eviction: 'original' stays, 'derived' evicts first.
        n_inj = _inject_warmup_attrhc_typed(
            attrhc_cache, attrhc_decomposer, bundle.text_enc, warmup_set,
        )
        log.info("AttrHC shared cache: %d warmup entries injected (originals+derived)", n_inj)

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
        # v7-main: stamp priority on the adaptive cache too. The legacy
        # _inject_warmup_attrhc does not stamp priority; the typed variant
        # does. We use the typed variant so originals survive eviction
        # in both static and adaptive caches.
        n_inj = _inject_warmup_attrhc_typed(
            adaptive_cache, attrhc_decomposer, bundle.text_enc, warmup_set,
        )
        log.info("AttrHC-adaptive: %d warmup entries injected (fresh cache, typed inject)", n_inj)
        runner = AttrHCAdaptiveRunner(
            bundle.retriever, gen_llm,
            cache=adaptive_cache,
            decomposer=attrhc_decomposer,
            text_enc=bundle.text_enc,
            fallback_threshold=args.threshold,
            top_k=args.top_k,
        )
        rows, agg = _run_with_checkpoint(evaluate_attrhc, runner, test_examples,
                                          "attrhc_adaptive", out_dir)
        summary["attrhc_adaptive"] = agg
        _print_summary_crag("attrhc_adaptive", agg)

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
    # Per-stratum counts (for v6-v2 3-stratum mode, this reports per-stratum
    # n; for legacy single-hn mode it reports n_hn_test).
    type_counts: dict[str, int] = {}
    for ex in test_examples:
        t = ex.meta.get("type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1

    def _cos_stats(examples: list) -> dict:
        cos = [ex.meta.get("cosine", 0.0) for ex in examples
               if ex.meta.get("cosine", 0.0) > 0]
        if not cos:
            return {"min": 0, "median": 0, "max": 0, "n_with_cos": 0}
        return {
            "min": round(min(cos), 4),
            "median": round(sorted(cos)[len(cos)//2], 4),
            "max": round(max(cos), 4),
            "n_with_cos": len(cos),
        }

    summary["_meta"] = {
        "n_test": len(test_examples),
        "n_by_type": type_counts,
        "capacity": args.capacity,
        "threshold": args.threshold,
        "test_mode": "v6_v2_3stratum" if (args.test_paraphrase or args.test_hn or args.test_novel) else "legacy_hn_only",
        "cosines": {
            "all_with_cos": _cos_stats(test_examples),
            "by_type": {
                t: _cos_stats([ex for ex in test_examples if ex.meta.get("type") == t])
                for t in type_counts
            },
        },
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log.info("Summary saved → %s", summary_path)

    # Pretty-print comparison table (stratum-aware primary metric).
    # For hn/novel strata: PRIMARY = FP rate (cache wrongly-HIT rate).
    # For paraphrase stratum: PRIMARY = F1 (cache HIT should serve right answer).
    is_v6v2 = (args.test_paraphrase or args.test_hn or args.test_novel)
    if is_v6v2:
        n_para = type_counts.get("paraphrase", 0)
        n_hn = type_counts.get("hard_neg", 0)
        n_novel = type_counts.get("novel", 0)
        log.info("\n=== Cross-system comparison v6-v2 3-stratum (n=%d: para=%d, hn=%d, novel=%d) ===",
                 len(test_examples), n_para, n_hn, n_novel)
        log.info("(Per-stratum PRIMARY: paraphrase→F1, hn→FP, novel→FP)")
    else:
        log.info("\n=== Cross-system comparison on v7 main high_cos_hn (n=%d) ===",
                 len(test_examples))
        log.info("(PRIMARY metric = FP rate: how often cache wrongly serves an hn)")
    log.info("%-22s %5s %5s %5s %5s %6s",
             "system", "FP*", "hit", "F1", "paraF1", "llm")
    log.info("-" * 60)
    f1_nocache = summary.get("gptcache_off", {}).get("f1", 0.0)
    f1_attrhc_off = summary.get("attrhc_off", {}).get("f1", 0.0)
    fp_attrhc_static = summary.get("attrhc_static", {}).get("false_positive_rate", 0.0)
    fp_attrhc_adaptive = summary.get("attrhc_adaptive", {}).get("false_positive_rate", 0.0)
    for cfg in all_systems:
        if cfg in summary:
            agg = summary[cfg]
            # Per-stratum F1 (paraphrase → F1 of served answer)
            para_f1 = agg.get("by_type", {}).get("paraphrase", {}).get("f1", 0.0)
            log.info("%-22s %5.3f %5.3f %6.3f %5.3f %5d",
                     cfg,
                     agg["false_positive_rate"],
                     agg["cache_hit_rate"],
                     agg["f1"],
                     para_f1,
                     agg.get("llm_calls", 0))
    log.info("\n(no-cache F1 floor: gptcache_off=%.3f  attrhc_off=%.3f)",
             f1_nocache, f1_attrhc_off)
    log.info("(AttrHC systems: static FP=%.3f  adaptive FP=%.3f → diff=%.4f)",
             fp_attrhc_static, fp_attrhc_adaptive,
             fp_attrhc_adaptive - fp_attrhc_static)


if __name__ == "__main__":
    sys.exit(main())
