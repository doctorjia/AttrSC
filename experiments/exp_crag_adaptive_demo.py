"""Adaptive threshold capability demonstration on CRAG.

Problem diagnosed in main experiment:
  At threshold=0.85 typed_hard_neg hit rate = 0% for ALL systems, so the
  adaptive model has no false-positive signal to learn from — identical to static.

This script demonstrates adaptive capability by:
  1. Lowering threshold to 0.70 so typed_hard_neg queries produce false positives
  2. Adding oracle feedback on HIT events (gold_answer F1 ≥ 0.5 as label)
  3. Running WarmupCalibrator: cross-entry cosine × answer-overlap observations
     give each entry mixed (correct, incorrect) labels before testing starts
  4. Comparing:
       attrhc_static_070     — fixed τ=0.70, no learning
       attrhc_adaptive_070   — WarmupCalibrator + oracle feedback, τ_i adapts

Expected result:
  static_070   hn FP rate ≈ constant (whatever 0.70 produces)
  adaptive_070 hn FP rate decreases in later query windows as per-entry
                thresholds rise above 0.70 for entries matched to hn queries

Usage:
    python -m experiments.exp_crag_adaptive_demo \\
        --crag-dir  cache/crag_balanced \\
        --db-cache  cache/crag_enriched_local.pkl \\
        --backend   openai_compat --model gpt-4.1-mini \\
        --base-url  https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --out       results/exp_crag_adaptive_demo_v1
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from attrhc.cache import AttrHC, LookupState
from attrhc.cache.online_learner import PerEntryOnlineLearner
from attrhc.cache.tier2_lookup import lookup_tier2_adaptive
from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.metrics import f1_score, exact_match
from attrhc.rag.prompts import GEN_SYSTEM, GEN_USER_TMPL
from attrhc.retrieval import ContentDB, DenseRetriever
from attrhc.utils import ensure_dir, set_seed

from data_pipeline.common import QAExample
from experiments.common import build_pipeline
from experiments.exp_crag_main import (
    _CRAG_STRATA,
    _aggregate_crag,
    _print_summary_crag,
    load_crag_dataset,
)
from experiments.exp_msmarco_balanced import (
    _append_checkpoint,
    _inject_warmup_attrhc,
    _load_checkpoint,
)

log = logging.getLogger("exp_crag_adaptive_demo")


# ── Oracle-feedback adaptive runner ──────────────────────────────────────────

class AttrHCStaticRunner070:
    """AttrHC two-tier lookup at fixed τ=0.70, no learning."""

    def __init__(self, cache: AttrHC, decomposer, text_enc,
                 retriever: DenseRetriever, llm,
                 threshold: float = 0.70, top_k: int = 8):
        self.cache = cache
        self.decomposer = decomposer
        self.text_enc = text_enc
        self.retriever = retriever
        self.llm = llm
        self.threshold = threshold
        self.top_k = top_k
        self._learner = PerEntryOnlineLearner(fallback_threshold=threshold)
        # No cache.register_learner() — observations follow the entry.

    def run(self, query: str, gold_answer: str = "") -> dict:
        t0 = time.time()
        decomp = self.decomposer(query)
        q_emb = self.text_enc.encode([query])[0].astype("float32")

        t2 = lookup_tier2_adaptive(self.cache, list(decomp.sub_goals), q_emb, self._learner)

        if t2.state == LookupState.ALL:
            return {
                "answer": t2.answer or "",
                "hit": True, "hit_score": round(t2.cos, 4),
                "entry_id": t2.entry.entry_id if t2.entry else "",
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": False, "retrieve_ms": 0.0, "generate_ms": 0.0,
            }

        t_ret = time.time()
        docs = self.retriever.retrieve(query, top_k=self.top_k)
        retrieve_ms = (time.time() - t_ret) * 1000.0
        t_gen = time.time()
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(docs))
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        return {
            "answer": resp.text.strip(),
            "hit": False, "hit_score": 0.0, "entry_id": "",
            "latency_ms": (time.time() - t0) * 1000.0,
            "llm_called": True,
            "retrieve_ms": round(retrieve_ms, 1),
            "generate_ms": round(t_gen, 1),
        }


class AttrHCAdaptiveOracleRunner:
    """AttrHC-adaptive with oracle gold-answer feedback on both HIT and MISS.

    Feedback protocol:
      HIT  → f1(cached_answer, gold_answer) ≥ 0.5 = correct
             learner.update(entry, (omega, phi_attr, phi_pres), correct)
      MISS → AEJ judges entry.answer vs retrieved docs (zero-oracle fallback)
             learner.update(entry, (omega, phi_attr, phi_pres), aej_correct)

    This gives both positive (high-cos HIT paraphrases) and negative
    (moderate-cos HIT hn queries) observations, enabling logistic refit.
    """

    def __init__(self, cache: AttrHC, decomposer, text_enc,
                 retriever: DenseRetriever, llm,
                 fallback_threshold: float = 0.70, top_k: int = 8):
        self.cache = cache
        self.decomposer = decomposer
        self.text_enc = text_enc
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.learner = PerEntryOnlineLearner(fallback_threshold=fallback_threshold)
        # No cache.register_learner() — observations follow the entry.

    def run(self, query: str, gold_answer: str = "") -> dict:
        t0 = time.time()
        decomp = self.decomposer(query)
        q_emb = self.text_enc.encode([query])[0].astype("float32")

        t2 = lookup_tier2_adaptive(self.cache, list(decomp.sub_goals), q_emb, self.learner)

        if t2.state == LookupState.ALL:
            cached_answer = t2.answer or ""
            # Oracle feedback: is cached answer correct for this query?
            if gold_answer and t2.entry is not None:
                correct = f1_score(cached_answer, [gold_answer]) >= 0.5
                self.learner.update(t2.entry, t2.features, correct)
            return {
                "answer": cached_answer,
                "hit": True, "hit_score": round(t2.cos, 4),
                "entry_id": t2.entry.entry_id if t2.entry else "",
                "latency_ms": (time.time() - t0) * 1000.0,
                "llm_called": False, "retrieve_ms": 0.0, "generate_ms": 0.0,
            }

        t_ret = time.time()
        docs = self.retriever.retrieve(query, top_k=self.top_k)
        retrieve_ms = (time.time() - t_ret) * 1000.0
        t_gen = time.time()
        evidence = "\n".join(f"[{i}] {d.text}" for i, (d, _) in enumerate(docs))
        resp = self.llm.generate(
            GEN_USER_TMPL.format(query=query, evidence=evidence or "(none)"),
            system=GEN_SYSTEM,
        )
        answer = resp.text.strip()
        generate_ms = (time.time() - t_gen) * 1000.0

        # MISS feedback: use gold if available, else AEJ
        if t2.entry is not None:
            try:
                if gold_answer:
                    correct = f1_score(t2.entry.answer if isinstance(t2.entry.answer, str)
                                       else str(t2.entry.answer),
                                       [gold_answer]) >= 0.5
                else:
                    from attrhc.cache.aej import AttributeEnhancedJudge
                    aej = AttributeEnhancedJudge()
                    doc_texts = [d.text for d, _ in docs]
                    correct, _ = aej.judge(
                        str(t2.entry.answer), doc_texts, list(decomp.sub_goals)
                    )
                self.learner.update(t2.entry, t2.features, correct)
            except Exception as exc:
                log.debug("feedback error: %s", exc)

        return {
            "answer": answer,
            "hit": False, "hit_score": 0.0, "entry_id": "",
            "latency_ms": (time.time() - t0) * 1000.0,
            "llm_called": True,
            "retrieve_ms": round(retrieve_ms, 1),
            "generate_ms": round(generate_ms, 1),
        }


# ── WarmupCalibrator ─────────────────────────────────────────────────────────

def _calibrate_adaptive(
    cache: AttrHC,
    learner: PerEntryOnlineLearner,
    warmup_examples: list[QAExample],
    text_enc,
    decomposer,
) -> None:
    """Pre-populate learner with 3-signal (ω, φ_attr, φ_pres) observations.

    For each entry e_i in cache, compute cosine similarity and attribute/term
    signals against every warmup query q_j.  Label:
      correct=True  if F1(e_i.answer, q_j.answers[0]) >= 0.5
      correct=False otherwise

    Also marks self-match as (1.0, φ_attr_self, φ_pres_self, True).

    This gives each entry a balanced mix of positive (high-cos, same-answer)
    and negative (varying-cos, different-answer) observations so that 3D
    logistic regression can fit per-entry conditioned thresholds.
    """
    from attrhc.cache.three_signal import phi_attr as compute_phi_attr, phi_pres as compute_phi_pres
    from attrhc.retrieval.skyline_retriever import _key_terms

    entries = list(cache.entries.values())

    log.info("Calibrating %d entries × %d warmup queries (3-signal) ...", len(entries), len(warmup_examples))

    # Encode all warmup queries and decompose for phi signals
    warmup_texts = [ex.question for ex in warmup_examples]
    warmup_embs = text_enc.encode(warmup_texts)  # (N, dim)
    warmup_answers = [ex.answers[0] if ex.answers else "" for ex in warmup_examples]

    # Pre-decompose all warmup queries to get sub_goals (for phi signals)
    warmup_sub_goals = []
    for ex in warmup_examples:
        try:
            decomp = decomposer(ex.question)
            warmup_sub_goals.append(list(decomp.sub_goals))
        except Exception:
            warmup_sub_goals.append([])

    n_obs = 0
    for entry in entries:
        e_emb = entry.query_embedding  # (dim,)
        if e_emb is None:
            continue
        e_ans = str(entry.answer) if entry.answer is not None else ""

        # Self-match: decompose entry's own question to get self phi signals
        try:
            self_decomp = decomposer(entry.question)
            self_sub_goals = list(self_decomp.sub_goals)
        except Exception:
            self_sub_goals = []
        phi_a_self = compute_phi_attr(entry, self_sub_goals) if self_sub_goals else 1.0
        phi_p_self = compute_phi_pres(entry, _key_terms(self_sub_goals)) if self_sub_goals else 1.0
        learner.warmup_update(entry, (1.0, phi_a_self, phi_p_self), True)
        n_obs += 1

        # Cross-entry observations
        for j, (w_emb, w_ans, sub_goals) in enumerate(zip(warmup_embs, warmup_answers, warmup_sub_goals)):
            cos = float(np.dot(e_emb, np.asarray(w_emb, dtype="float32")))
            if cos < 0.50:
                continue  # too dissimilar — not informative
            correct = f1_score(e_ans, [w_ans]) >= 0.5
            # Compute phi signals for this (entry, warmup_query) pair
            phi_a = compute_phi_attr(entry, sub_goals) if sub_goals else 0.0
            phi_p = compute_phi_pres(entry, _key_terms(sub_goals)) if sub_goals else 0.0
            learner.warmup_update(entry, (cos, phi_a, phi_p), correct)
            n_obs += 1

    learner.fit_all_after_warmup(cache)
    st = learner.stats(cache)
    log.info("Calibration done: %d observations, %d entries fitted, τ_pop=%.4f",
             n_obs, st["entries_fitted"], st["population_threshold"])


# ── Evaluation ───────────────────────────────────────────────────────────────

def _evaluate_oracle(
    runner,
    examples: list[QAExample],
    config_name: str,
) -> tuple[list[dict], dict]:
    """Evaluate runner with oracle gold_answer passed on each call."""
    rows: list[dict] = []
    for i, ex in enumerate(examples):
        gold = str(ex.answers[0]) if ex.answers else ""
        try:
            res = runner.run(ex.question, gold_answer=gold)
            em = exact_match(res["answer"], [gold])
            f1 = f1_score(res["answer"], [gold])
            rows.append({
                "qid": ex.qid,
                "seq": i,
                "type": ex.meta.get("type", "unknown"),
                "query": ex.question,
                "gold": gold,
                "answer": res["answer"],
                "hit": res["hit"],
                "hit_score": res["hit_score"],
                "em": em,
                "f1": f1,
                "latency_ms": round(res["latency_ms"], 1),
                "llm_called": res["llm_called"],
            })
            if (i + 1) % 50 == 0:
                log.info("[%s] %d/%d done", config_name, i + 1, len(examples))
        except Exception as exc:
            log.warning("[%s] %s error: %s", config_name, ex.qid, exc)
            rows.append({"qid": ex.qid, "seq": i, "error": str(exc)})
    return rows, _aggregate_crag(rows)


def _window_stats(rows: list[dict], window: int = 100) -> list[dict]:
    """Compute hn FP rate in sequential windows for convergence analysis."""
    windows = []
    for start in range(0, len(rows), window):
        chunk = rows[start: start + window]
        valid = [r for r in chunk if "error" not in r]
        if not valid:
            continue
        hn = [r for r in valid if r.get("type") == "typed_hard_neg"]
        hits = [r for r in valid if r.get("hit", False)]
        hn_hits = [r for r in hn if r.get("hit", False)]
        hn_fp = [r for r in hn_hits if r.get("f1", 0.0) < 0.5]
        windows.append({
            "window_start": start,
            "window_end": start + len(chunk),
            "n": len(valid),
            "hit_rate": len(hits) / len(valid),
            "hn_hit_rate": len(hn_hits) / max(len(hn), 1),
            "hn_fp_count": len(hn_fp),
            "hn_fp_rate": len(hn_fp) / max(len(hn_hits), 1) if hn_hits else 0.0,
        })
    return windows


def _print_windows(name: str, windows: list[dict]) -> None:
    log.info("[%s] Per-window analysis (window=100 queries):", name)
    log.info("  %-20s %8s %10s %12s %10s",
             "window", "n", "hit_rate", "hn_hit_rate", "hn_fp_rate")
    for w in windows:
        log.info("  [%4d-%4d]    %4d  %8.3f  %10.3f  %10.3f",
                 w["window_start"], w["window_end"],
                 w["n"], w["hit_rate"], w["hn_hit_rate"], w["hn_fp_rate"])


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AttrHC adaptive capability demo (threshold=0.70, oracle feedback)"
    )
    p.add_argument("--crag-dir",  default="cache/crag_balanced")
    p.add_argument("--db-cache",  default="cache/crag_enriched_local.pkl")
    p.add_argument("--capacity",  type=int, default=200)
    p.add_argument("--top-k",     type=int, default=8)
    p.add_argument("--threshold", type=float, default=0.70,
                   help="Lower threshold to produce hn false positives")
    p.add_argument("--seed",      type=int, default=42)
    p.add_argument("--backend",   default="openai_compat")
    p.add_argument("--model",     default="gpt-4.1-mini")
    p.add_argument("--base-url",  default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--out",       default="results/exp_crag_adaptive_demo_v1")
    p.add_argument("--window",    type=int, default=100,
                   help="Query window size for convergence analysis")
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

    encoder_cfg = EncoderConfig(text_model=args.text_model)
    llm_cfg = LLMConfig(
        backend=args.backend, model_id=args.model,
        base_url=args.base_url, api_key_env=args.api_key_env,
    )
    bundle = build_pipeline(
        encoder_cfg=encoder_cfg, llm_cfg=llm_cfg,
        cache_cfg=CacheConfig(max_capacity=args.capacity),
        decomp_llm_cfg=llm_cfg, enrich_docs=False,
    )
    bundle.pipeline.write_back = False

    log.info("Loading pre-built ContentDB from %s ...", args.db_cache)
    prebuilt = ContentDB.load(args.db_cache)
    bundle.db.add_many(prebuilt._docs.values())
    log.info("ContentDB ready: %d docs", len(bundle.db))

    dense_retriever = DenseRetriever(db=bundle.db, encoder=bundle.text_enc)
    gen_llm = bundle.pipeline.gen_llm
    decomposer = RuleBasedDecomposer()

    log.info("Threshold for this demo: %.2f (main experiment used 0.85)", args.threshold)
    log.info("=" * 60)

    # ── Config 1: static at threshold=0.70 ───────────────────────────────────
    log.info("=== attrhc_static_%.2f ===", args.threshold)
    static_cache = AttrHC(max_capacity=args.capacity)
    _inject_warmup_attrhc(static_cache, decomposer, bundle.text_enc, warmup_examples)

    static_runner = AttrHCStaticRunner070(
        cache=static_cache, decomposer=decomposer, text_enc=bundle.text_enc,
        retriever=dense_retriever, llm=gen_llm,
        threshold=args.threshold, top_k=args.top_k,
    )

    static_out = out_dir / f"attrhc_static_{args.threshold:.2f}_per_query.jsonl"
    static_existing = _load_checkpoint(static_out)
    n_done = len(static_existing)
    static_remaining = test_examples[n_done:]
    if static_remaining:
        new_rows, _ = _evaluate_oracle(static_runner, static_remaining,
                                       f"attrhc_static_{args.threshold:.2f}")
        _append_checkpoint(static_out, new_rows)
    static_rows = static_existing + _load_checkpoint(static_out)[n_done:]
    static_agg = _aggregate_crag(static_rows)
    _print_summary_crag(f"attrhc_static_{args.threshold:.2f}", static_agg)
    static_windows = _window_stats(static_rows, args.window)
    _print_windows(f"attrhc_static_{args.threshold:.2f}", static_windows)

    # ── Config 2: adaptive + WarmupCalibrator + oracle feedback ──────────────
    log.info("=== attrhc_adaptive_oracle_%.2f ===", args.threshold)
    adaptive_cache = AttrHC(max_capacity=args.capacity)
    _inject_warmup_attrhc(adaptive_cache, decomposer, bundle.text_enc, warmup_examples)

    adaptive_runner = AttrHCAdaptiveOracleRunner(
        cache=adaptive_cache, decomposer=decomposer, text_enc=bundle.text_enc,
        retriever=dense_retriever, llm=gen_llm,
        fallback_threshold=args.threshold, top_k=args.top_k,
    )

    log.info("Running WarmupCalibrator for adaptive runner ...")
    _calibrate_adaptive(adaptive_cache, adaptive_runner.learner, warmup_examples,
                        bundle.text_enc, decomposer)

    adaptive_out = out_dir / f"attrhc_adaptive_oracle_{args.threshold:.2f}_per_query.jsonl"
    adaptive_existing = _load_checkpoint(adaptive_out)
    n_done = len(adaptive_existing)
    adaptive_remaining = test_examples[n_done:]
    if adaptive_remaining:
        new_rows, _ = _evaluate_oracle(adaptive_runner, adaptive_remaining,
                                       f"attrhc_adaptive_oracle_{args.threshold:.2f}")
        _append_checkpoint(adaptive_out, new_rows)
    adaptive_rows = adaptive_existing + _load_checkpoint(adaptive_out)[n_done:]
    adaptive_agg = _aggregate_crag(adaptive_rows)
    _print_summary_crag(f"attrhc_adaptive_oracle_{args.threshold:.2f}", adaptive_agg)
    adaptive_windows = _window_stats(adaptive_rows, args.window)
    _print_windows(f"attrhc_adaptive_oracle_{args.threshold:.2f}", adaptive_windows)

    # ── Summary comparison ────────────────────────────────────────────────────
    summary = {
        f"attrhc_static_{args.threshold:.2f}": {
            "agg": static_agg,
            "windows": static_windows,
        },
        f"attrhc_adaptive_oracle_{args.threshold:.2f}": {
            "agg": adaptive_agg,
            "windows": adaptive_windows,
        },
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log.info("Summary saved → %s", summary_path)

    log.info("\n%s", "=" * 70)
    log.info("COMPARISON TABLE")
    log.info("%-42s %6s %8s %8s %8s",
             "config", "F1", "para_hit", "hn_hit", "hn_FP")
    log.info("-" * 70)
    for cfg, data in summary.items():
        a = data["agg"]
        bt = a.get("by_type", {})
        log.info("%-42s %6.3f %8.3f %8.3f %8.3f",
                 cfg, a["f1"],
                 bt.get("paraphrase", {}).get("hit_rate", 0),
                 bt.get("typed_hard_neg", {}).get("hit_rate", 0),
                 bt.get("typed_hard_neg", {}).get("fp_rate", 0))

    log.info("\nCONVERGENCE: hn_hit_rate per %d-query window", args.window)
    log.info("%-15s  " + "  ".join(f"w{i}" for i in range(len(static_windows))),
             "config")
    for cfg, data in summary.items():
        wins = data["windows"]
        short = cfg.split("_")[1][:8]
        vals = "  ".join(f"{w['hn_hit_rate']:.3f}" for w in wins)
        log.info("%-15s  %s", short, vals)


if __name__ == "__main__":
    main()
