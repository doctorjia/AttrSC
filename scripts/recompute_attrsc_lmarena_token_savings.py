#!/usr/bin/env python3
"""Reaccount recorded AnswerReuse-Arena runs without model calls or threshold tuning.

Run with --update-summaries to update the source JSON summaries as well as the
CSV/JSON comparison. Original summary bytes are backed up once in the output
directory. Raw traces, model checkpoints and benchmark selections are untouched.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.cache_token_accounting import (
    HIGH_LEVEL_METRIC_DEFINITIONS,
    TOKEN_ACCOUNTING_VERSION,
    token_savings,
)
from scripts.eval_lmarena_hard_negative_caches import compute_high_level_metrics
from scripts.eval_attrsc_lmarena_track_b_native import (
    Confusion,
    _mean_summary,
    _round_summary,
)

ACCOUNTING = {
    "version": TOKEN_ACCOUNTING_VERSION,
    "definition": HIGH_LEVEL_METRIC_DEFINITIONS,
}
NAMES = {
    "gptcache": "GPTCache", "gencache": "GenCache", "vcache": "vCache",
    "attrsc": "AttrSC", "cortex": "Cortex", "krites": "Krites",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_tokens(shared):
    ids = np.load(shared / "query_ids.npy", allow_pickle=False)
    tokens = np.load(shared / "generation_token_counts.npy", allow_pickle=False)
    assert len(ids) == len(tokens) and len(set(map(int, ids))) == len(ids)
    return {int(qid): int(count) for qid, count in zip(ids, tokens, strict=True)}


def read_trace(path, provenance):
    digest = hashlib.sha256()
    records = []
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            records.append(json.loads(line))
    provenance[str(path.relative_to(ROOT))] = digest.hexdigest()
    return records


def assert_counts(actual, expected):
    for key in ("tp", "fp", "tn", "fn"):
        assert actual[key] == expected[key], (key, actual[key], expected[key])


def comparison_row(name, protocol, metrics, savings, *, population, rounds=1, threshold=None):
    return {
        "method": name,
        "protocol": protocol,
        "threshold": threshold,
        "evaluated_events_per_round": population,
        "rounds": rounds,
        "hit_rate": metrics["hit_rate"],
        "precision": metrics["precision"],
        "recall": metrics.get("recall_tpr", metrics.get("recall")),
        "fpr": metrics.get("fpr", metrics.get("false_positive_rate")),
        "net_tokens_saved_per_evaluated_query": savings,
    }


def reaccount_mvr_round(summary, records, tokens):
    counts = Counter()
    gross = correct = 0
    for row in records:
        if row["hit"]:
            assert isinstance(row["returned_correct"], bool)
            outcome = "tp" if row["returned_correct"] else "fp"
            gross += tokens[row["query_id"]]
            if row["returned_correct"]:
                correct += tokens[row["query_id"]]
        else:
            outcome = "fn" if row["reusable_answer_available"] else "tn"
        counts[outcome] += 1
    assert_counts(counts, summary)
    assert len(records) == summary["events"]
    old = summary["high_level_metrics"]
    assert gross == old["generation_avoided_tokens"]
    return token_savings(
        generation_avoided_tokens=gross,
        correct_hit_avoided_tokens=correct,
        evaluated_query_events=len(records),
        judge_tokens=old["judge_tokens"],
        cache_construction_tokens=old["cache_construction_tokens"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "analysis/attrsc_lmarena_correct_hit_statistics")
    parser.add_argument("--update-summaries", action="store_true")
    args = parser.parse_args()
    updates = {}
    provenance = {}
    rows = []
    pair_root = ROOT / "results/attrsc_lmarena_six_caches"
    online_root = ROOT / "results/attrsc_lmarena_track_b_global"
    mvr_root = ROOT / "results/attrsc_lmarena_track_b_decontaminated_v1/mvr_cache"
    tokens = load_tokens(online_root / "shared")
    pair_summary = read_json(pair_root / "summary_all.json")
    replay_counts = Counter()
    replay_gross = replay_correct = 0

    for system, name in NAMES.items():
        total_gross = total_correct = total_judge = total_events = 0
        expected = pair_summary["systems"][system]
        for path in sorted((pair_root / system).glob("shard-*/summary.json")):
            summary = read_json(path)
            assert summary["complete"]
            records = read_trace(path.with_name("trace.jsonl"), provenance)
            assert_counts(Counter(row["outcome"] for row in records), summary["metrics"])
            accounting = compute_high_level_metrics(records, summary, tokens)
            summary["high_level_metrics"] = accounting
            summary["token_accounting"] = ACCOUNTING
            updates[path] = summary
            total_gross += accounting["generation_avoided_tokens"]
            total_correct += accounting["correct_hit_avoided_tokens"]
            total_judge += accounting["judge_tokens"]
            total_events += accounting["evaluated_query_events"]
            if system == "gptcache":
                for row in records:
                    hit = row["score"] >= 0.8
                    positive = row["ground_truth_label"] == 1
                    replay_counts[("tp" if positive else "fp") if hit else ("fn" if positive else "tn")] += 1
                    if hit:
                        replay_gross += tokens[row["test_query_id"]]
                        if positive:
                            replay_correct += tokens[row["test_query_id"]]
        old = expected["high_level_metrics"]
        assert total_events == expected["metrics"]["decisions"]
        assert total_gross == old["generation_avoided_tokens"]
        assert total_judge == old["judge_tokens"]
        accounting = token_savings(
            generation_avoided_tokens=total_gross,
            correct_hit_avoided_tokens=total_correct,
            evaluated_query_events=total_events,
            judge_tokens=total_judge,
            cache_construction_tokens=old["cache_construction_tokens"],
        )
        accounting["fpr"] = expected["metrics"]["false_positive_rate"]
        expected["high_level_metrics"] = accounting
        rows.append(comparison_row(name, "pairwise", expected["metrics"],
            accounting["net_tokens_saved_per_evaluated_query"], population=total_events, threshold=0.85))
        print(f"{name}: {accounting['net_tokens_saved_per_evaluated_query']:.6f}", flush=True)

    pair_summary["token_accounting"].update(ACCOUNTING)
    note = "Net savings credit only correct_hit_avoided_tokens (TP); incorrect hits receive zero credit."
    notes = pair_summary["token_accounting"].setdefault("notes", [])
    if note not in notes:
        notes.append(note)
    updates[pair_root / "summary_all.json"] = pair_summary
    updates[pair_root / "high_level_metrics.json"] = {
        "benchmark": pair_summary["benchmark"],
        "strictly_comparable_trial_sets": pair_summary["strictly_comparable_trial_sets"],
        "token_accounting": pair_summary["token_accounting"],
        "systems": {name: result["high_level_metrics"] for name, result in pair_summary["systems"].items()},
    }

    online = read_json(online_root / "summary_three_rounds.json")
    updated_rounds = {}
    for system in ("gencache", "vcache"):
        updated_rounds[system] = []
        for seed in online["seeds"]:
            path = online_root / system / f"seed_{seed}/summary.json"
            summary = read_json(path)
            assert summary["complete"]
            records = read_trace(path.with_name("trace.jsonl"), provenance)
            assert_counts(Counter(row["operational_outcome"] for row in records), summary["operational_confusion"])
            old = summary["high_level_metrics"]
            counts = {key: summary["operational_confusion"][key] for key in ("tp", "fp", "tn", "fn")}
            candidates = {key: summary["actual_candidate_confusion"][key] for key in counts}
            recomputed = _round_summary(records=records, operational=Confusion(**counts),
                candidate=Confusion(**candidates), token_counts=tokens,
                construction_tokens=old["cache_construction_tokens"])
            assert recomputed["high_level_metrics"]["generation_avoided_tokens"] == old["generation_avoided_tokens"]
            assert recomputed["response_quality"] == summary["response_quality"]
            summary["high_level_metrics"] = recomputed["high_level_metrics"]
            summary["temporal_deciles"] = recomputed["temporal_deciles"]
            summary["token_accounting"] = ACCOUNTING
            updates[path] = summary
            updated_rounds[system].append(summary)
        # Keep every existing classification metric and its uncertainty unchanged.
        for key in ("net_saved_tokens", "net_tokens_saved_per_evaluated_query", "correct_hit_avoided_tokens", "incorrect_hit_avoided_tokens"):
            online["metrics"][system][key] = _mean_summary([float(s["high_level_metrics"][key]) for s in updated_rounds[system]])
        m = {key: value["mean"] for key, value in online["metrics"][system].items()}
        rows.append(comparison_row(NAMES[system], "online", m,
            m["net_tokens_saved_per_evaluated_query"], population=len(tokens), rounds=len(online["seeds"])))
        print(f"{NAMES[system]} online: {m['net_tokens_saved_per_evaluated_query']:.6f}", flush=True)
    for key in ("net_saved_tokens", "net_tokens_saved_per_evaluated_query", "correct_hit_avoided_tokens", "incorrect_hit_avoided_tokens"):
        differences = [float(a["high_level_metrics"][key]) - float(b["high_level_metrics"][key])
            for a, b in zip(updated_rounds["gencache"], updated_rounds["vcache"], strict=True)]
        online["paired_seed_differences"][key] = {"gencache_minus_vcache": _mean_summary(differences)}
    online["rounds"] = updated_rounds
    online["token_accounting"] = ACCOUNTING
    updates[online_root / "summary_three_rounds.json"] = online

    mvr = read_json(mvr_root / "aggregate.json")
    manifest = read_json(mvr_root / "manifest.json")
    mvr_tokens = load_tokens(mvr_root.parent / "shared")
    mvr_rounds = []
    for seed in mvr["seeds"]:
        path = mvr_root / f"seed_{seed}/summary.json"
        summary = read_json(path)
        assert summary["complete"]
        records = read_trace(path.with_name("trace.jsonl"), provenance)
        summary["high_level_metrics"] = reaccount_mvr_round(summary, records, mvr_tokens)
        summary["token_accounting"] = ACCOUNTING
        updates[path] = summary
        mvr_rounds.append(summary)
    manifest["summaries"] = mvr_rounds
    manifest["token_accounting"] = ACCOUNTING
    updates[mvr_root / "manifest.json"] = manifest
    mvr["net_saved_tokens_per_seed"] = [s["high_level_metrics"]["net_saved_tokens"] for s in mvr_rounds]
    mvr["token_accounting"] = ACCOUNTING
    mvr_values = [s["high_level_metrics"]["net_tokens_saved_per_evaluated_query"] for s in mvr_rounds]
    mvr["metrics"]["net_tokens_saved_per_evaluated_query"] = {
        "mean": statistics.mean(mvr_values), "sample_std": statistics.stdev(mvr_values), "per_seed": mvr_values,
    }
    updates[mvr_root / "aggregate.json"] = mvr
    rows.append(comparison_row("MVR-Cache", "online", {k: v["mean"] for k, v in mvr["metrics"].items()},
        statistics.mean(mvr_values), population=mvr["events_per_round"], rounds=len(mvr["seeds"])))
    print(f"MVR-Cache online: {statistics.mean(mvr_values):.6f}", flush=True)

    replay_n = sum(replay_counts.values())
    replay_metrics = {
        **dict(replay_counts),
        "hit_rate": (replay_counts["tp"] + replay_counts["fp"]) / replay_n,
        "precision": replay_counts["tp"] / (replay_counts["tp"] + replay_counts["fp"]),
        "recall": replay_counts["tp"] / (replay_counts["tp"] + replay_counts["fn"]),
        "fpr": replay_counts["fp"] / (replay_counts["fp"] + replay_counts["tn"]),
    }
    replay_accounting = token_savings(generation_avoided_tokens=replay_gross,
        correct_hit_avoided_tokens=replay_correct, evaluated_query_events=replay_n)
    rows.append(comparison_row("GPTCache", "pairwise replay", replay_metrics,
        replay_accounting["net_tokens_saved_per_evaluated_query"], population=replay_n, threshold=0.8))

    # All trace/count reconciliation completes before any original summary is replaced.
    if args.update_summaries:
        for path in updates:
            backup = args.out_dir / "original_summaries" / path.relative_to(ROOT)
            if not backup.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                backup.write_bytes(path.read_bytes())
        for path, value in updates.items():
            write_json(path, value)
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": "AnswerReuse-Arena",
        "token_accounting": ACCOUNTING,
        "rows": rows,
        "gptcache_threshold_0_8_replay": {"metrics": replay_metrics, "high_level_metrics": replay_accounting},
        "trace_sha256": provenance,
        "source_summaries_updated": args.update_summaries,
        "updated_summary_files": [str(p.relative_to(ROOT)) for p in updates] if args.update_summaries else [],
        "notes": [
            "Classification metrics, thresholds, orders and model weights are unchanged.",
            "Online rows are arithmetic means of the original three seed rounds.",
            "Pairwise and online protocols and their populations differ; rows are not a single matched ranking.",
            "Threshold 0.8 is a fixed-threshold replay, not a separate model run or a pre-registered default.",
        ],
    }
    write_json(args.out_dir / "statistics.json", result)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Method", "Hit Rate ↑", "Hit Precision ↑", "Recall ↑", "FPR ↓", "Net Tokens Saved / Query ↑"])
        for row in rows:
            label = f"{row['method']} ({row['protocol']}"
            if row["method"] == "GPTCache" and row["threshold"] is not None:
                label += f", threshold={row['threshold']}"
            label += ")"
            writer.writerow([label, *[f"{100*row[k]:.3f}%" for k in ("hit_rate", "precision", "recall", "fpr")],
                f"{row['net_tokens_saved_per_evaluated_query']:+,.2f}"])
    print(f"Wrote {args.out_dir / 'comparison.csv'}; updated {len(updates) if args.update_summaries else 0} source summaries.")


if __name__ == "__main__":
    main()
