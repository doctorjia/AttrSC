"""Budget-driven calibration and matched offline baselines for VLDB AttrSC.

This is a no-LLM Track-A runner.  It uses a validation/calibration split to
derive decision thresholds from a user-specified global error budget
(`alpha_sys`), then evaluates the derived decision rule on the held-out test
split.

The intended cache state for this experiment is original-only warmup:

  python -m scripts.build_attrsc_warmup_state \
    --warmup-base cache/crag_repeat_v2/warmup_620.jsonl \
    --original-only --capacity 620 \
    --out cache/attrsc_warmup_v5_cap620_original_only.pkl
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from attrhc.cache import AttrSC
from attrhc.cache.tau_v5 import compute_tau_v5
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.encoders.text_encoder import TextEncoder
from attrhc.utils import ensure_dir, set_seed

log = logging.getLogger("vldb_budget_calibration")

PROMOTED_CHECKS = {"C1.1", "C1.2", "C1.3", "C1.4", "C1.6"}


@dataclass(frozen=True)
class Example:
    qid: str
    src_qid: str
    question: str
    qtype: str
    gold: str


@dataclass
class Obs:
    qid: str
    qtype: str
    question: str
    is_positive: bool
    hard_pass: bool
    cos_typed: float
    cos_nogate: float
    adj_typed: float
    adj_nogate: float
    phi_typed: float
    phi_pres_typed: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VLDB budget-driven calibration replay")
    p.add_argument("--data-dir", default="cache/crag_repeat_v2")
    p.add_argument("--warmup-state", default="cache/attrsc_warmup_v5_cap620_original_only.pkl")
    p.add_argument("--capacity", type=int, default=620)
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/vldb_ablation/budget_calibration")
    p.add_argument("--alpha-sys", default="0.01,0.03,0.05,0.10",
                   help="Comma-separated global negative-acceptance budgets")
    p.add_argument("--enabled-checks", default="C1.1,C1.2,C1.3,C1.4,C1.6")
    p.add_argument("--fixed-threshold", type=float, default=0.85)
    p.add_argument("--tau-alpha", type=float, default=0.07)
    p.add_argument("--tau-beta", type=float, default=0.07)
    p.add_argument("--tau-gamma", type=float, default=0.0)
    p.add_argument("--tau-min", type=float, default=0.0,
                   help="Unclipped lower bound for deriving tau_base; use 0 for calibration")
    p.add_argument("--tau-max", type=float, default=1.05,
                   help="Unclipped upper bound for deriving tau_base")
    p.add_argument("--source-split", choices=["by-src-qid", "none"], default="by-src-qid",
                   help="Use disjoint source qids for calibration and test")
    p.add_argument("--calib-source-frac", type=float, default=0.5,
                   help="Fraction of source qids assigned to calibration when --source-split=by-src-qid")
    p.add_argument("--no-per-query", action="store_true")
    return p.parse_args()


def _answer(row: dict[str, Any]) -> str:
    answers = row.get("answers")
    if answers:
        return str(answers[0])
    return str(row.get("answer") or row.get("a") or "")


def load_jsonl(path: Path, qtype: str) -> list[Example]:
    out: list[Example] = []
    with path.open() as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            q = row.get("question") or row.get("q") or ""
            if not q:
                continue
            out.append(Example(
                qid=str(row.get("qid") or row.get("src_qid") or f"{qtype}_{i}"),
                src_qid=str(row.get("src_qid") or row.get("original_qid") or row.get("qid") or f"{qtype}_{i}"),
                question=str(q),
                qtype=qtype,
                gold=_answer(row),
            ))
    return out


def load_calibration(data_dir: Path) -> list[Example]:
    return (
        load_jsonl(data_dir / "warmup" / "calibration_paras.jsonl", "paraphrase")
        + load_jsonl(data_dir / "warmup" / "calibration_hn.jsonl", "hard_neg")
    )


def load_test(data_dir: Path) -> list[Example]:
    return (
        load_jsonl(data_dir / "test" / "test_paraphrase.jsonl", "paraphrase")
        + load_jsonl(data_dir / "test" / "test_hn.jsonl", "hard_neg")
        + load_jsonl(data_dir / "test" / "test_novel.jsonl", "novel")
    )


def split_by_source(
    calibration: list[Example],
    test: list[Example],
    *,
    seed: int,
    calib_frac: float,
) -> tuple[list[Example], list[Example], dict[str, Any]]:
    """Assign source qids to calibration/test partitions deterministically.

    Calibration rows and test rows are generated from the same 620 source qids.
    For a paper-valid budget check, threshold derivation and held-out testing
    should not use the same source qids.  This function keeps calibration rows
    whose src_qid is in the calibration source partition and test rows whose
    src_qid is in the complementary held-out partition.
    """
    import random

    source_ids = sorted({e.src_qid for e in calibration if e.src_qid})
    if len(source_ids) < 2:
        raise ValueError("Need at least two source qids for --source-split=by-src-qid")
    rng = random.Random(seed)
    rng.shuffle(source_ids)
    n_calib = max(1, min(len(source_ids) - 1, int(round(len(source_ids) * calib_frac))))
    calib_sources = set(source_ids[:n_calib])
    test_sources = set(source_ids[n_calib:])
    calibration_out = [e for e in calibration if e.src_qid in calib_sources]
    test_out = [e for e in test if e.src_qid not in calib_sources]
    heldout_sources = {e.src_qid for e in test_out if e.src_qid}
    meta = {
        "source_split": "by-src-qid",
        "n_source_ids": len(source_ids),
        "n_calib_source_ids": len(calib_sources),
        "n_test_source_ids": len(heldout_sources),
        "n_reused_test_source_ids": len(test_sources),
        "calib_source_frac": calib_frac,
        "seed": seed,
    }
    return calibration_out, test_out, meta


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    an = a / (np.linalg.norm(a) + 1e-9)
    bn = b / (np.linalg.norm(b) + 1e-9)
    return float(np.dot(an, bn))


def parse_checks(value: str) -> set[str] | None:
    text = (value or "").strip()
    if not text or text.lower() == "all":
        return None
    return {p.strip() for p in text.split(",") if p.strip()}


def observe(
    cache: AttrSC,
    examples: list[Example],
    embeddings: np.ndarray,
    decomps: list[Any],
    *,
    enabled_checks: set[str] | None,
    tau_alpha: float,
    tau_beta: float,
    tau_gamma: float,
    tau_min: float,
    tau_max: float,
) -> list[Obs]:
    observations: list[Obs] = []
    entries = list(cache.entries.values())
    for ex, q_emb, decomp in zip(examples, embeddings, decomps):
        q_emb = q_emb.astype("float32")
        typed_candidates = [
            e for e in entries
            if cache._passes_hard_gate(
                e,
                list(decomp.sub_goals),
                test_content_tokens=set(decomp.content_tokens),
                enabled_checks=enabled_checks,
            )
        ]

        def best(candidates):
            best_entry = None
            best_cos = -2.0
            for entry in candidates:
                cos = _cosine(q_emb, entry.query_embedding)
                if cos > best_cos:
                    best_cos = cos
                    best_entry = entry
            return best_entry, best_cos

        typed_entry, cos_typed = best(typed_candidates)
        nogate_entry, cos_nogate = best(entries)

        adj_typed = 0.0
        phi_typed = 0.0
        phi_pres_typed = 0.0
        if typed_entry is not None:
            tau0, *_ = compute_tau_v5(
                typed_entry,
                list(decomp.sub_goals),
                ex.question,
                tau_base=0.0,
                alpha=tau_alpha,
                beta=tau_beta,
                gamma=tau_gamma,
                tau_min=tau_min,
                tau_max=tau_max,
            )
            adj_typed = float(tau0)
            phi_typed = float(cache._compute_phi_attr_score(typed_entry, list(decomp.sub_goals)))
            try:
                from attrhc.cache.three_signal import phi_pres
                from attrhc.retrieval.skyline_retriever import _key_terms
                phi_pres_typed = float(phi_pres(typed_entry, _key_terms(list(decomp.sub_goals))))
            except Exception:
                phi_pres_typed = 0.0

        adj_nogate = 0.0
        if nogate_entry is not None:
            tau0, *_ = compute_tau_v5(
                nogate_entry,
                list(decomp.sub_goals),
                ex.question,
                tau_base=0.0,
                alpha=tau_alpha,
                beta=tau_beta,
                gamma=tau_gamma,
                tau_min=tau_min,
                tau_max=tau_max,
            )
            adj_nogate = float(tau0)

        observations.append(Obs(
            qid=ex.qid,
            qtype=ex.qtype,
            question=ex.question,
            is_positive=ex.qtype == "paraphrase",
            hard_pass=typed_entry is not None,
            cos_typed=float(cos_typed),
            cos_nogate=float(cos_nogate),
            adj_typed=adj_typed,
            adj_nogate=adj_nogate,
            phi_typed=phi_typed,
            phi_pres_typed=phi_pres_typed,
        ))
    return observations


def threshold_from_budget(neg_scores: list[float], alpha_sys: float) -> float:
    valid = sorted([s for s in neg_scores if math.isfinite(s) and s > -1.5], reverse=True)
    if not valid:
        return 1.01
    allowed = max(0, int(math.floor(alpha_sys * len(valid))))
    if allowed >= len(valid):
        return -2.0
    return valid[allowed] + 1e-6


def summarize(name: str, obs: list[Obs], decisions: list[bool], params: dict[str, Any]) -> dict[str, Any]:
    n = len(obs)
    hits = sum(decisions)
    para_total = sum(o.is_positive for o in obs)
    neg_total = n - para_total
    para_hits = sum(d and o.is_positive for o, d in zip(obs, decisions))
    neg_hits = sum(d and not o.is_positive for o, d in zip(obs, decisions))
    precision = para_hits / hits if hits else 0.0
    return {
        "method": name,
        "params": params,
        "n": n,
        "hits": hits,
        "hit_rate": round(hits / max(n, 1), 6),
        "para_hits": para_hits,
        "para_hit_rate": round(para_hits / max(para_total, 1), 6),
        "negative_accepts": neg_hits,
        "negative_accept_rate": round(neg_hits / max(neg_total, 1), 6),
        "wrong_return_probability": round(neg_hits / max(n, 1), 6),
        "cache_decision_precision": round(precision, 6),
        "ehr": round((para_hits - neg_hits) / max(n, 1), 6),
    }


def decisions_for(obs: list[Obs], method: str, threshold: float) -> list[bool]:
    if method == "global_nogate":
        return [o.cos_nogate >= threshold for o in obs]
    if method == "typed_fixed":
        return [o.hard_pass and o.cos_typed >= threshold for o in obs]
    if method == "budget_attrsc_typed":
        return [o.hard_pass and (o.cos_typed - o.adj_typed) >= threshold for o in obs]
    if method == "budget_nogate_residual":
        return [o.cos_nogate >= -1.5 and (o.cos_nogate - o.adj_nogate) >= threshold for o in obs]
    raise ValueError(method)


def run_supervised(calib: list[Obs], test: list[Obs], alpha_sys: float) -> dict[str, Any]:
    try:
        from sklearn.linear_model import LogisticRegression
    except Exception as exc:
        return {
            "method": "supervised_logreg_gate",
            "skipped": True,
            "reason": f"sklearn unavailable: {exc}",
            "params": {"alpha_sys": alpha_sys},
        }

    def X(rows: list[Obs]) -> np.ndarray:
        return np.asarray([
            [
                o.cos_typed,
                o.cos_nogate,
                o.adj_typed,
                o.phi_typed,
                o.phi_pres_typed,
                1.0 if o.hard_pass else 0.0,
            ]
            for o in rows
        ], dtype=np.float32)

    y = np.asarray([1 if o.is_positive else 0 for o in calib], dtype=np.int32)
    if len(set(y.tolist())) < 2:
        return {
            "method": "supervised_logreg_gate",
            "skipped": True,
            "reason": "calibration labels contain only one class",
            "params": {"alpha_sys": alpha_sys},
        }
    model = LogisticRegression(max_iter=500, class_weight="balanced")
    model.fit(X(calib), y)
    calib_prob = model.predict_proba(X(calib))[:, 1]
    neg_probs = [float(p) for p, o in zip(calib_prob, calib) if not o.is_positive]
    thr = threshold_from_budget(neg_probs, alpha_sys)
    test_prob = model.predict_proba(X(test))[:, 1]
    decisions = [float(p) >= thr for p in test_prob]
    return summarize(
        "supervised_logreg_gate",
        test,
        decisions,
        {"alpha_sys": alpha_sys, "derived_prob_threshold": round(thr, 6)},
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out)
    ensure_dir(out_dir)

    cache = AttrSC.load_state(args.warmup_state)
    if cache.max_capacity != args.capacity:
        raise ValueError(f"warmup state capacity={cache.max_capacity}; expected {args.capacity}")
    enabled_checks = parse_checks(args.enabled_checks)
    log.info("Loaded cache entries=%d capacity=%d checks=%s", len(cache.entries), cache.max_capacity, enabled_checks)

    data_dir = Path(args.data_dir)
    calib_examples = load_calibration(data_dir)
    test_examples = load_test(data_dir)
    split_meta: dict[str, Any] = {"source_split": "none"}
    if args.source_split == "by-src-qid":
        calib_examples, test_examples, split_meta = split_by_source(
            calib_examples,
            test_examples,
            seed=args.seed,
            calib_frac=args.calib_source_frac,
        )
        log.info(
            "Source split: calibration rows=%d test rows=%d meta=%s",
            len(calib_examples), len(test_examples), split_meta,
        )
    if not calib_examples or not test_examples:
        raise ValueError("Source split produced empty calibration or test examples")
    encoder = TextEncoder(model_name=args.text_model, batch_size=32, normalize=True)
    decomposer = RuleBasedDecomposer()

    t0 = time.time()
    calib_emb = encoder.encode([e.question for e in calib_examples])
    test_emb = encoder.encode([e.question for e in test_examples])
    calib_decomp = [decomposer(e.question) for e in calib_examples]
    test_decomp = [decomposer(e.question) for e in test_examples]
    log.info("Encoded/decomposed %d calibration + %d test examples in %.1fs",
             len(calib_examples), len(test_examples), time.time() - t0)

    calib_obs = observe(
        cache, calib_examples, calib_emb, calib_decomp,
        enabled_checks=enabled_checks,
        tau_alpha=args.tau_alpha,
        tau_beta=args.tau_beta,
        tau_gamma=args.tau_gamma,
        tau_min=args.tau_min,
        tau_max=args.tau_max,
    )
    test_obs = observe(
        cache, test_examples, test_emb, test_decomp,
        enabled_checks=enabled_checks,
        tau_alpha=args.tau_alpha,
        tau_beta=args.tau_beta,
        tau_gamma=args.tau_gamma,
        tau_min=args.tau_min,
        tau_max=args.tau_max,
    )

    alpha_values = [float(x) for x in args.alpha_sys.split(",") if x.strip()]
    results: list[dict[str, Any]] = []

    for alpha_sys in alpha_values:
        global_thr = threshold_from_budget(
            [o.cos_nogate for o in calib_obs if not o.is_positive],
            alpha_sys,
        )
        typed_budget_thr = threshold_from_budget(
            [o.cos_typed - o.adj_typed for o in calib_obs if not o.is_positive and o.hard_pass],
            alpha_sys,
        )
        nogate_resid_thr = threshold_from_budget(
            [o.cos_nogate - o.adj_nogate for o in calib_obs if not o.is_positive],
            alpha_sys,
        )

        results.append(summarize(
            "tuned_global_threshold_nogate",
            test_obs,
            decisions_for(test_obs, "global_nogate", global_thr),
            {"alpha_sys": alpha_sys, "derived_threshold": round(global_thr, 6)},
        ))
        results.append(summarize(
            "typed_gate_fixed_tier2",
            test_obs,
            decisions_for(test_obs, "typed_fixed", args.fixed_threshold),
            {"alpha_sys": alpha_sys, "fixed_threshold": args.fixed_threshold},
        ))
        results.append(summarize(
            "budget_attrsc_typed",
            test_obs,
            decisions_for(test_obs, "budget_attrsc_typed", typed_budget_thr),
            {
                "alpha_sys": alpha_sys,
                "derived_tau_base": round(typed_budget_thr, 6),
                "alpha": args.tau_alpha,
                "beta": args.tau_beta,
                "gamma": args.tau_gamma,
                "enabled_checks": sorted(enabled_checks) if enabled_checks is not None else "all",
            },
        ))
        results.append(summarize(
            "no_typed_gate_same_residual_estimator",
            test_obs,
            decisions_for(test_obs, "budget_nogate_residual", nogate_resid_thr),
            {"alpha_sys": alpha_sys, "derived_tau_base": round(nogate_resid_thr, 6)},
        ))
        results.append(run_supervised(calib_obs, test_obs, alpha_sys))

    output = {
        "_meta": {
            "stage": "budget_calibration_track_A_no_llm",
            "data_dir": args.data_dir,
            "warmup_state": args.warmup_state,
            "capacity": args.capacity,
            "text_model": args.text_model,
            **split_meta,
            "calibration_counts": {
                "n": len(calib_obs),
                "positive": sum(o.is_positive for o in calib_obs),
                "negative": sum(not o.is_positive for o in calib_obs),
            },
            "test_counts": {
                "n": len(test_obs),
                "positive": sum(o.is_positive for o in test_obs),
                "negative": sum(not o.is_positive for o in test_obs),
            },
        },
        "results": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(output, indent=2, ensure_ascii=False))
    if not args.no_per_query:
        with (out_dir / "test_observations.jsonl").open("w") as f:
            for row in test_obs:
                f.write(json.dumps(row.__dict__, ensure_ascii=False) + "\n")
    for row in results:
        if row.get("skipped"):
            print(f"{row['method']:<40} SKIP {row.get('reason', '')}")
        else:
            print(
                f"{row['method']:<40} alpha={row['params'].get('alpha_sys')} "
                f"EHR={row['ehr']:+.4f} neg={row['negative_accept_rate']:.4f} "
                f"para={row['para_hit_rate']:.4f} precision={row['cache_decision_precision']:.4f}"
            )


if __name__ == "__main__":
    main()
