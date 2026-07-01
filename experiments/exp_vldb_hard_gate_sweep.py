"""Hard-gate threshold sensitivity for VLDB AttrSC.

Reviewer-facing goal: make explicit whether entity fuzzy matching, time overlap,
and numeric tolerance are hand-set constants or calibrated/swept knobs.

This is a no-LLM replay over the held-out test split.  It monkey-patches the
small hard-gate helper thresholds only inside each variant, leaving cache state
and Tier-2 tau fixed.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

import attrhc.cache.attrhc as attrhc_mod
from attrhc.cache import AttrSC
from attrhc.cache.attrhc import LookupState
from attrhc.cache.tier2_lookup_v5 import lookup_tier2_v5
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.decompose.schema import NumericSubGoal, TimeSubGoal
from attrhc.encoders.text_encoder import TextEncoder
from attrhc.utils import ensure_dir, set_seed

log = logging.getLogger("vldb_hard_gate_sweep")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VLDB hard-gate sensitivity replay")
    p.add_argument("--data-dir", default="cache/crag_repeat_v2")
    p.add_argument("--warmup-state", default="cache/attrsc_warmup_v5_cap620_original_only.pkl")
    p.add_argument("--capacity", type=int, default=620)
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/vldb_ablation/hard_gate_sweep")
    p.add_argument("--enabled-checks", default="C1.1,C1.2,C1.3,C1.4,C1.6")
    p.add_argument("--entity-thresholds", default="80,85,90,95")
    p.add_argument("--time-overlaps", default="0.25,0.50,0.75,1.00")
    p.add_argument("--numeric-rel-tols", default="0.05,0.10,0.20")
    p.add_argument("--alpha-sys", type=float, default=0.05,
                   help="Validation negative-acceptance budget used to select calibrated gates")
    p.add_argument("--source-split", choices=["by-src-qid", "none"], default="by-src-qid",
                   help="Use disjoint source qids for hard-gate calibration and test")
    p.add_argument("--calib-source-frac", type=float, default=0.5)
    p.add_argument("--tau-base", type=float, default=0.85)
    p.add_argument("--alpha", type=float, default=0.07)
    p.add_argument("--beta", type=float, default=0.07)
    p.add_argument("--gamma", type=float, default=0.0)
    p.add_argument("--tau-min", type=float, default=0.75)
    p.add_argument("--tau-max", type=float, default=0.97)
    return p.parse_args()


def parse_checks(value: str) -> set[str] | None:
    text = (value or "").strip()
    if not text or text.lower() == "all":
        return None
    return {p.strip() for p in text.split(",") if p.strip()}


def parse_floats(value: str) -> list[float]:
    return [float(x) for x in value.split(",") if x.strip()]


def parse_ints(value: str) -> list[int]:
    return [int(x) for x in value.split(",") if x.strip()]


def _answer(row: dict[str, Any]) -> str:
    answers = row.get("answers")
    if answers:
        return str(answers[0])
    return str(row.get("answer") or row.get("a") or "")


def load_examples(data_dir: Path, split: str) -> list[dict[str, str]]:
    if split == "test":
        rels = [
            ("paraphrase", "test/test_paraphrase.jsonl"),
            ("hard_neg", "test/test_hn.jsonl"),
            ("novel", "test/test_novel.jsonl"),
        ]
    elif split == "calibration":
        rels = [
            ("paraphrase", "warmup/calibration_paras.jsonl"),
            ("hard_neg", "warmup/calibration_hn.jsonl"),
        ]
    else:
        raise ValueError(f"unknown split: {split}")
    rows: list[dict[str, str]] = []
    for qtype, rel in rels:
        with (data_dir / rel).open() as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                row = json.loads(line)
                q = row.get("question") or row.get("q") or ""
                if not q:
                    continue
                rows.append({
                    "qid": str(row.get("qid") or row.get("src_qid") or f"{qtype}_{i}"),
                    "src_qid": str(row.get("src_qid") or row.get("original_qid") or row.get("qid") or f"{qtype}_{i}"),
                    "question": str(q),
                    "qtype": qtype,
                    "gold": _answer(row),
                })
    return rows


def split_by_source(
    calibration: list[dict[str, str]],
    test: list[dict[str, str]],
    *,
    seed: int,
    calib_frac: float,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    source_ids = sorted({r.get("src_qid", "") for r in calibration if r.get("src_qid")})
    if len(source_ids) < 2:
        raise ValueError("Need at least two source qids for --source-split=by-src-qid")
    rng = random.Random(seed)
    rng.shuffle(source_ids)
    n_calib = max(1, min(len(source_ids) - 1, int(round(len(source_ids) * calib_frac))))
    calib_sources = set(source_ids[:n_calib])
    test_sources = set(source_ids[n_calib:])
    test_out = [r for r in test if r.get("src_qid") not in calib_sources]
    heldout_sources = {r.get("src_qid") for r in test_out if r.get("src_qid")}
    meta = {
        "source_split": "by-src-qid",
        "n_source_ids": len(source_ids),
        "n_calib_source_ids": len(calib_sources),
        "n_test_source_ids": len(heldout_sources),
        "n_reused_test_source_ids": len(test_sources),
        "calib_source_frac": calib_frac,
        "seed": seed,
    }
    return (
        [r for r in calibration if r.get("src_qid") in calib_sources],
        test_out,
        meta,
    )


def variant_family(name: str) -> str:
    if name.startswith("entity_fuzzy_"):
        return "entity_fuzzy"
    if name.startswith("time_overlap_"):
        return "time_overlap"
    if name.startswith("numeric_rel_tol_"):
        return "numeric_rel_tol"
    return "control"


def select_budget_variant(summaries: list[dict[str, Any]], *, alpha_sys: float) -> dict[str, Any]:
    acceptable = [s for s in summaries if s["negative_accept_rate"] <= alpha_sys]
    if acceptable:
        return max(
            acceptable,
            key=lambda s: (s["para_hit_rate"], s["cache_decision_precision"], s["ehr"]),
        )
    return min(
        summaries,
        key=lambda s: (s["negative_accept_rate"], -s["para_hit_rate"], -s["ehr"]),
    )


def make_time_match(overlap_threshold: float):
    def _match_time(bucket, goal: TimeSubGoal) -> bool:
        t0 = attrhc_mod._parse_iso_to_ts(goal.start)
        t1 = attrhc_mod._parse_iso_to_ts(goal.end)
        if t0 is None and t1 is None:
            return False
        if t0 is None:
            t0 = t1
        if t1 is None:
            t1 = t0
        point_goal = (t0 == t1)
        for p in bucket.payloads:
            if not isinstance(p.value, (tuple, list)) or len(p.value) < 2:
                continue
            try:
                ps, pe = float(p.value[0]), float(p.value[1])
            except (TypeError, ValueError):
                ps = attrhc_mod._parse_iso_to_ts(str(p.value[0]))
                pe = attrhc_mod._parse_iso_to_ts(str(p.value[1]))
                if ps is None:
                    ps = pe
                if pe is None:
                    pe = ps
                if ps is None:
                    continue
            if point_goal:
                if float(ps) <= float(t0) <= float(pe):
                    return True
            elif attrhc_mod._jaccard_interval(float(ps), float(pe), float(t0), float(t1)) >= overlap_threshold:
                return True
        return False
    return staticmethod(_match_time)


def make_numeric_match(rel_tol: float):
    def _match_numeric(bucket, goal: NumericSubGoal, scale: float = 1.0) -> bool:
        try:
            goal_val = float(goal.value)
        except (TypeError, ValueError):
            return False
        for p in bucket.payloads:
            try:
                entry_val = float(p.value)
            except (TypeError, ValueError):
                continue
            denom = max(abs(entry_val), 1.0)
            if abs(goal_val - entry_val) / denom <= rel_tol:
                return True
        return False
    return staticmethod(_match_numeric)


@contextmanager
def patched_gate(*, entity_threshold: int | None = None, time_overlap: float | None = None,
                 numeric_rel_tol: float | None = None):
    old_entity = attrhc_mod._FUZZY_ENTITY_THRESHOLD
    old_time = AttrSC.__dict__["_match_time"]
    old_numeric = AttrSC.__dict__["_match_numeric"]
    try:
        if entity_threshold is not None:
            attrhc_mod._FUZZY_ENTITY_THRESHOLD = entity_threshold
        if time_overlap is not None:
            AttrSC._match_time = make_time_match(time_overlap)
        if numeric_rel_tol is not None:
            AttrSC._match_numeric = make_numeric_match(numeric_rel_tol)
        yield
    finally:
        attrhc_mod._FUZZY_ENTITY_THRESHOLD = old_entity
        AttrSC._match_time = old_time
        AttrSC._match_numeric = old_numeric


def replay_variant(
    name: str,
    cache: AttrSC,
    examples: list[dict[str, str]],
    embeddings: np.ndarray,
    decomps: list[Any],
    *,
    enabled_checks: set[str] | None,
    tau_base: float,
    alpha: float,
    beta: float,
    gamma: float,
    tau_min: float,
    tau_max: float,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for ex, q_emb, decomp in zip(examples, embeddings, decomps):
        t2 = lookup_tier2_v5(
            cache,
            list(decomp.sub_goals),
            q_emb.astype("float32"),
            ex["question"],
            tau_base=tau_base,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            tau_min=tau_min,
            tau_max=tau_max,
            test_content_tokens=set(decomp.content_tokens),
            enabled_checks=enabled_checks,
        )
        hit = t2.state == LookupState.ALL
        rows.append({
            **ex,
            "hit": hit,
            "hit_score": float(t2.cos),
            "tau": float(t2.tau),
            "miss_reason": "" if hit else ("no_candidate" if t2.entry is None else "score_below_tau"),
        })

    n = len(rows)
    hits = sum(r["hit"] for r in rows)
    para_total = sum(r["qtype"] == "paraphrase" for r in rows)
    neg_total = n - para_total
    para_hits = sum(r["hit"] and r["qtype"] == "paraphrase" for r in rows)
    neg_hits = sum(r["hit"] and r["qtype"] != "paraphrase" for r in rows)
    return {
        "variant": name,
        "n": n,
        "hits": hits,
        "hit_rate": round(hits / max(n, 1), 6),
        "para_hit_rate": round(para_hits / max(para_total, 1), 6),
        "negative_accept_rate": round(neg_hits / max(neg_total, 1), 6),
        "cache_decision_precision": round(para_hits / max(hits, 1), 6),
        "wrong_return_probability": round(neg_hits / max(n, 1), 6),
        "ehr": round((para_hits - neg_hits) / max(n, 1), 6),
        "rows": rows,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out)
    ensure_dir(out_dir)

    cache = AttrSC.load_state(args.warmup_state)
    if cache.max_capacity != args.capacity:
        raise ValueError(f"warmup state capacity={cache.max_capacity}; expected {args.capacity}")
    data_dir = Path(args.data_dir)
    calib_examples = load_examples(data_dir, "calibration")
    examples = load_examples(data_dir, "test")
    split_meta: dict[str, Any] = {"source_split": "none"}
    if args.source_split == "by-src-qid":
        calib_examples, examples, split_meta = split_by_source(
            calib_examples,
            examples,
            seed=args.seed,
            calib_frac=args.calib_source_frac,
        )
        log.info(
            "Source split: calibration rows=%d test rows=%d meta=%s",
            len(calib_examples), len(examples), split_meta,
        )
    if not calib_examples or not examples:
        raise ValueError("Source split produced empty calibration or test examples")
    encoder = TextEncoder(model_name=args.text_model, batch_size=32, normalize=True)
    decomposer = RuleBasedDecomposer()
    calib_embeddings = encoder.encode([e["question"] for e in calib_examples])
    calib_decomps = [decomposer(e["question"]) for e in calib_examples]
    embeddings = encoder.encode([e["question"] for e in examples])
    decomps = [decomposer(e["question"]) for e in examples]
    enabled_checks = parse_checks(args.enabled_checks)

    variants: list[tuple[str, dict[str, Any]]] = [("control", {})]
    variants += [(f"entity_fuzzy_{v}", {"entity_threshold": v}) for v in parse_ints(args.entity_thresholds)]
    variants += [(f"time_overlap_{v:.2f}", {"time_overlap": v}) for v in parse_floats(args.time_overlaps)]
    variants += [(f"numeric_rel_tol_{v:.2f}", {"numeric_rel_tol": v}) for v in parse_floats(args.numeric_rel_tols)]

    calibration_summaries = []
    for name, patch_kwargs in variants:
        with patched_gate(**patch_kwargs):
            calibration_summary = replay_variant(
                name,
                cache,
                calib_examples,
                calib_embeddings,
                calib_decomps,
                enabled_checks=enabled_checks,
                tau_base=args.tau_base,
                alpha=args.alpha,
                beta=args.beta,
                gamma=args.gamma,
                tau_min=args.tau_min,
                tau_max=args.tau_max,
            )
        calibration_summary.pop("rows")
        calibration_summaries.append({"params": patch_kwargs, **calibration_summary})

    selected_by_family: dict[str, dict[str, Any]] = {}
    for family in sorted({variant_family(s["variant"]) for s in calibration_summaries} - {"control"}):
        family_summaries = [s for s in calibration_summaries if variant_family(s["variant"]) == family]
        selected_by_family[family] = select_budget_variant(family_summaries, alpha_sys=args.alpha_sys)
        log.info(
            "Selected hard gate family=%s variant=%s on calibration alpha_sys=%.3f neg=%.4f para=%.4f",
            family,
            selected_by_family[family]["variant"],
            args.alpha_sys,
            selected_by_family[family]["negative_accept_rate"],
            selected_by_family[family]["para_hit_rate"],
        )

    summaries = []
    for name, patch_kwargs in variants:
        log.info("Running %s", name)
        with patched_gate(**patch_kwargs):
            summary = replay_variant(
                name,
                cache,
                examples,
                embeddings,
                decomps,
                enabled_checks=enabled_checks,
                tau_base=args.tau_base,
                alpha=args.alpha,
                beta=args.beta,
                gamma=args.gamma,
                tau_min=args.tau_min,
                tau_max=args.tau_max,
            )
        rows = summary.pop("rows")
        summaries.append({"params": patch_kwargs, **summary})
        with (out_dir / f"{name}_per_query.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"{name:<24} EHR={summary['ehr']:+.4f} "
            f"neg={summary['negative_accept_rate']:.4f} "
            f"para={summary['para_hit_rate']:.4f} "
            f"precision={summary['cache_decision_precision']:.4f}"
        )

    for family, selected in selected_by_family.items():
        name = f"calibrated_{family}_{selected['variant']}"
        patch_kwargs = dict(selected.get("params") or {})
        log.info("Running %s from validation selection", name)
        with patched_gate(**patch_kwargs):
            summary = replay_variant(
                name,
                cache,
                examples,
                embeddings,
                decomps,
                enabled_checks=enabled_checks,
                tau_base=args.tau_base,
                alpha=args.alpha,
                beta=args.beta,
                gamma=args.gamma,
                tau_min=args.tau_min,
                tau_max=args.tau_max,
            )
        rows = summary.pop("rows")
        summary["selected_on_calibration"] = {
            k: v for k, v in selected.items()
            if k not in {"rows"}
        }
        summaries.append({"params": patch_kwargs, **summary})
        with (out_dir / f"{name}_per_query.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"{name:<24} EHR={summary['ehr']:+.4f} "
            f"neg={summary['negative_accept_rate']:.4f} "
            f"para={summary['para_hit_rate']:.4f} "
            f"precision={summary['cache_decision_precision']:.4f}"
        )

    output = {
        "_meta": {
            "data_dir": args.data_dir,
            "warmup_state": args.warmup_state,
            "capacity": args.capacity,
            "text_model": args.text_model,
            "alpha_sys": args.alpha_sys,
            **split_meta,
            "enabled_checks": sorted(enabled_checks) if enabled_checks is not None else "all",
            "calibration_counts": {
                "n": len(calib_examples),
                "positive": sum(e["qtype"] == "paraphrase" for e in calib_examples),
                "negative": sum(e["qtype"] != "paraphrase" for e in calib_examples),
            },
            "test_counts": {
                "n": len(examples),
                "positive": sum(e["qtype"] == "paraphrase" for e in examples),
                "negative": sum(e["qtype"] != "paraphrase" for e in examples),
            },
        },
        "calibration_results": calibration_summaries,
        "selected_by_family": selected_by_family,
        "results": summaries,
    }
    (out_dir / "summary.json").write_text(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
