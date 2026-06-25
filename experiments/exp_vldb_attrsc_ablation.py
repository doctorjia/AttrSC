"""VLDB AttrSC v5 ablation runner.

Stage A lookup replay for the current CRAG Repeat v2 / VLDB setting.  This
runner does not call the answer LLM: it loads the cap620 AttrSC warmup state,
replays test queries through `lookup_tier2_v5`, and reports EHR-oriented cache
lookup metrics for the ablation order described in
docs/experiments/2026-06-09-ablation-index.md.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from attrhc.cache import AttrSC
from attrhc.cache.attrhc import LookupState
from attrhc.cache.tier2_lookup_v5 import lookup_tier2_v5
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.encoders.text_encoder import TextEncoder
from attrhc.utils import ensure_dir, set_seed

log = logging.getLogger("vldb_attrsc_ablation")


@dataclass(frozen=True)
class ReplayExample:
    qid: str
    question: str
    qtype: str
    gold: str


@dataclass(frozen=True)
class Variant:
    group: str
    name: str
    tau_base: float = 0.85
    alpha: float = 0.07
    beta: float = 0.07
    gamma: float = 0.0
    tau_min: float = 0.75
    tau_max: float = 0.97
    enabled_checks: frozenset[str] | None = None
    note: str = ""


ALL_CHECKS = frozenset({"C1.1", "C1.2", "C1.3", "C1.4", "C1.5", "C1.6"})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VLDB AttrSC v5 Stage-A ablation replay")
    p.add_argument("--data-dir", default="cache/crag_repeat_v2")
    p.add_argument("--warmup-state", default="cache/attrsc_warmup_v5_cap620.pkl")
    p.add_argument("--capacity", type=int, default=620)
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/vldb_ablation/stageA_lookup_replay")
    p.add_argument(
        "--groups",
        nargs="*",
        default=["T1", "C1", "T2", "T3", "G1"],
        help="Ablation groups in run order. Choices: T1 C1 T2 T3 G1 all",
    )
    p.add_argument("--no-per-query", action="store_true",
                   help="Do not write per-query replay JSONL files")
    return p.parse_args()


def _answer(row: dict[str, Any]) -> str:
    answers = row.get("answers")
    if answers:
        return str(answers[0])
    return str(row.get("answer") or row.get("a") or "")


def load_stratum(path: Path, qtype: str) -> list[ReplayExample]:
    out: list[ReplayExample] = []
    with open(path) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            q = row.get("question") or row.get("q") or ""
            if not q:
                continue
            out.append(ReplayExample(
                qid=row.get("qid", f"{qtype}_{i}"),
                question=q,
                qtype=qtype,
                gold=_answer(row),
            ))
    return out


def load_examples(data_dir: Path) -> list[ReplayExample]:
    examples: list[ReplayExample] = []
    examples += load_stratum(data_dir / "test" / "test_paraphrase.jsonl", "paraphrase")
    examples += load_stratum(data_dir / "test" / "test_hn.jsonl", "hard_neg")
    examples += load_stratum(data_dir / "test" / "test_novel.jsonl", "novel")
    return examples


def build_variants(groups: list[str]) -> list[Variant]:
    if "all" in groups:
        groups = ["T1", "C1", "T2", "T3", "G1"]

    variants: list[Variant] = []
    for group in groups:
        if group == "T1":
            for tau_base in [0.78, 0.80, 0.82, 0.84, 0.85, 0.86]:
                variants.append(Variant(
                    group="T1",
                    name=f"T1_tau_base_{tau_base:.2f}",
                    tau_base=tau_base,
                    note="tau_base sweep; alpha=beta=0.07",
                ))
        elif group == "C1":
            variants.extend([
                Variant("C1", "C1_full", note="default closed-form tau"),
                Variant("C1", "C1_no_alpha", alpha=0.0),
                Variant("C1", "C1_no_beta", beta=0.07, alpha=0.07),
                Variant("C1", "C1_no_both", alpha=0.0, beta=0.0),
            ])
            # Correct the no-beta variant after construction for readability.
            variants[-2] = Variant("C1", "C1_no_beta", alpha=0.07, beta=0.0)
        elif group == "T2":
            for alpha in [0.00, 0.03, 0.05, 0.07, 0.10, 0.14]:
                for beta in [0.00, 0.03, 0.05, 0.07, 0.10, 0.14]:
                    variants.append(Variant(
                        group="T2",
                        name=f"T2_alpha_{alpha:.2f}_beta_{beta:.2f}",
                        alpha=alpha,
                        beta=beta,
                        note="2-D alpha/beta grid; tau_base=0.85",
                    ))
        elif group == "T3":
            for tau_max in [0.90, 0.93, 0.95, 0.97]:
                variants.append(Variant(
                    group="T3",
                    name=f"T3_tau_max_{tau_max:.2f}",
                    tau_max=tau_max,
                    note="tau_max sweep; tau_min=0.75",
                ))
            for tau_min in [0.70, 0.75, 0.80]:
                variants.append(Variant(
                    group="T3",
                    name=f"T3_tau_min_{tau_min:.2f}",
                    tau_min=tau_min,
                    note="tau_min sweep; tau_max=0.97",
                ))
        elif group == "G1":
            gate_variants = [
                ("G1_strict_all", None, "current production hard gate"),
                ("G1_without_C1.1_entity", ALL_CHECKS - {"C1.1"}, "drop entity gate"),
                ("G1_without_C1.2_geo", ALL_CHECKS - {"C1.2"}, "drop geo gate"),
                ("G1_without_C1.3_time_numeric_content", ALL_CHECKS - {"C1.3"}, "drop time/numeric/content gate"),
                ("G1_without_C1.4_type_coverage", ALL_CHECKS - {"C1.4"}, "drop warmup-to-test type coverage"),
                ("G1_without_C1.5_predicate", ALL_CHECKS - {"C1.5"}, "drop predicate gate"),
                ("G1_without_C1.6_struct", ALL_CHECKS - {"C1.6"}, "drop structural op gate"),
            ]
            for name, checks, note in gate_variants:
                variants.append(Variant(
                    group="G1",
                    name=name,
                    enabled_checks=checks,
                    note=note,
                ))
        else:
            raise ValueError(f"Unknown ablation group: {group}")
    return variants


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    mid = len(xs) // 2
    if len(xs) % 2:
        return xs[mid]
    return (xs[mid - 1] + xs[mid]) / 2.0


def replay_variant(
    variant: Variant,
    cache: AttrSC,
    examples: list[ReplayExample],
    embeddings: np.ndarray,
    decomps: list[Any],
    out_dir: Path,
    *,
    save_per_query: bool,
) -> dict[str, Any]:
    t0 = time.time()
    rows_path = out_dir / f"{variant.name}_per_query.jsonl"
    rows_f = open(rows_path, "w") if save_per_query else None

    by_type: dict[str, dict[str, Any]] = {}
    n = hits = para_hits = nonpara_hits = 0
    no_candidate = score_below_tau = 0
    hit_scores: list[float] = []
    miss_scores: list[float] = []
    taus: list[float] = []

    try:
        for ex, q_emb, decomp in zip(examples, embeddings, decomps):
            t2 = lookup_tier2_v5(
                cache,
                list(decomp.sub_goals),
                q_emb.astype("float32"),
                ex.question,
                tau_base=variant.tau_base,
                alpha=variant.alpha,
                beta=variant.beta,
                gamma=variant.gamma,
                tau_min=variant.tau_min,
                tau_max=variant.tau_max,
                test_content_tokens=set(decomp.content_tokens),
                enabled_checks=set(variant.enabled_checks) if variant.enabled_checks is not None else None,
            )
            hit = t2.state == LookupState.ALL
            n += 1
            if hit:
                hits += 1
                hit_scores.append(float(t2.cos))
                if ex.qtype == "paraphrase":
                    para_hits += 1
                else:
                    nonpara_hits += 1
            else:
                miss_scores.append(float(t2.cos))
                if t2.entry is None:
                    no_candidate += 1
                else:
                    score_below_tau += 1
            taus.append(float(t2.tau))

            bucket = by_type.setdefault(ex.qtype, {
                "n": 0,
                "hits": 0,
                "no_candidate": 0,
                "score_below_tau": 0,
            })
            bucket["n"] += 1
            if hit:
                bucket["hits"] += 1
            elif t2.entry is None:
                bucket["no_candidate"] += 1
            else:
                bucket["score_below_tau"] += 1

            if rows_f is not None:
                rows_f.write(json.dumps({
                    "qid": ex.qid,
                    "type": ex.qtype,
                    "query": ex.question,
                    "hit": hit,
                    "hit_score": round(float(t2.cos), 6),
                    "tau": round(float(t2.tau), 6),
                    "psi_exp": round(float(t2.psi_exp), 6),
                    "v_e": round(float(t2.v_e), 6),
                    "a_exp": round(float(t2.a_exp), 6),
                    "psi_struct": round(float(t2.psi_struct), 6),
                    "miss_reason": "" if hit else ("no_candidate" if t2.entry is None else "score_below_tau"),
                }, ensure_ascii=False) + "\n")
    finally:
        if rows_f is not None:
            rows_f.close()

    for bucket in by_type.values():
        bn = max(int(bucket["n"]), 1)
        bucket["hit_rate"] = round(bucket["hits"] / bn, 4)

    ehr = (para_hits - nonpara_hits) / max(n, 1)
    fp_rate = nonpara_hits / max(hits, 1) if hits else 0.0
    summary = {
        "group": variant.group,
        "variant": variant.name,
        "note": variant.note,
        "params": {
            "tau_base": variant.tau_base,
            "alpha": variant.alpha,
            "beta": variant.beta,
            "gamma": variant.gamma,
            "tau_min": variant.tau_min,
            "tau_max": variant.tau_max,
            "enabled_checks": sorted(variant.enabled_checks) if variant.enabled_checks is not None else None,
        },
        "n": n,
        "hits": hits,
        "para_hits": para_hits,
        "nonpara_hits": nonpara_hits,
        "ehr": round(ehr, 4),
        "hit_rate": round(hits / max(n, 1), 4),
        "para_hit_rate": round(para_hits / max(by_type.get("paraphrase", {}).get("n", 1), 1), 4),
        "fp_rate": round(fp_rate, 4),
        "no_candidate": no_candidate,
        "score_below_tau": score_below_tau,
        "median_hit_score": round(_median(hit_scores), 4),
        "median_miss_score": round(_median(miss_scores), 4),
        "median_tau": round(_median(taus), 4),
        "by_type": by_type,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out)
    ensure_dir(out_dir)

    state_path = Path(args.warmup_state)
    if not state_path.exists():
        raise FileNotFoundError(f"Warmup state not found: {state_path}")
    cache = AttrSC.load_state(state_path)
    if cache.max_capacity != args.capacity:
        raise ValueError(
            f"Warmup state capacity={cache.max_capacity}; expected --capacity={args.capacity}"
        )
    log.info("Loaded AttrSC warmup state: %s entries=%d capacity=%d",
             state_path, len(cache.entries), cache.max_capacity)

    examples = load_examples(Path(args.data_dir))
    log.info("Loaded %d test examples from %s", len(examples), args.data_dir)
    type_counts: dict[str, int] = {}
    for ex in examples:
        type_counts[ex.qtype] = type_counts.get(ex.qtype, 0) + 1
    log.info("Test counts: %s", type_counts)

    log.info("Loading encoder: %s", args.text_model)
    encoder = TextEncoder(model_name=args.text_model, batch_size=32, normalize=True)
    decomposer = RuleBasedDecomposer()

    log.info("Encoding and decomposing test queries...")
    t0 = time.time()
    embeddings = encoder.encode([ex.question for ex in examples])
    decomps = [decomposer(ex.question) for ex in examples]
    log.info("Prepared replay inputs in %.1fs", time.time() - t0)

    variants = build_variants(args.groups)
    log.info("Running %d variants in order: %s", len(variants), [v.group for v in variants])

    all_summaries: list[dict[str, Any]] = []
    variants_path = out_dir / "variants.jsonl"
    with open(variants_path, "w") as vf:
        for i, variant in enumerate(variants, 1):
            log.info("[%d/%d] %s", i, len(variants), variant.name)
            summary = replay_variant(
                variant,
                cache,
                examples,
                embeddings,
                decomps,
                out_dir,
                save_per_query=not args.no_per_query,
            )
            all_summaries.append(summary)
            vf.write(json.dumps(summary, ensure_ascii=False) + "\n")
            vf.flush()
            log.info(
                "%s: EHR=%+.4f hit=%.4f para=%.4f FP=%.4f no_candidate=%d below_tau=%d elapsed=%.1fs",
                variant.name,
                summary["ehr"],
                summary["hit_rate"],
                summary["para_hit_rate"],
                summary["fp_rate"],
                summary["no_candidate"],
                summary["score_below_tau"],
                summary["elapsed_sec"],
            )

    ranked = sorted(all_summaries, key=lambda r: (-r["ehr"], r["fp_rate"], -r["para_hit_rate"]))
    output = {
        "_meta": {
            "data_dir": args.data_dir,
            "warmup_state": args.warmup_state,
            "capacity": args.capacity,
            "text_model": args.text_model,
            "groups": args.groups,
            "n_examples": len(examples),
            "type_counts": type_counts,
            "stage": "A_lookup_replay_no_llm",
        },
        "ranked": ranked,
        "by_run_order": all_summaries,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    log.info("Summary saved: %s", summary_path)

    print("\nTop configurations by EHR:")
    for row in ranked[:20]:
        print(
            f"{row['variant']:<32} EHR={row['ehr']:+.4f} "
            f"hit={row['hit_rate']:.4f} para={row['para_hit_rate']:.4f} "
            f"FP={row['fp_rate']:.4f}"
        )


if __name__ == "__main__":
    main()
