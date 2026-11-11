"""Validate and summarize the three full SemBenchmarkCombo replay seeds."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.semcache_combo import METHODS, event_metrics, sha256, write_json
import pyarrow.parquet as pq


def csv_rows(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(campaign):
    paths = sorted([*(campaign / "full").glob("seed_*/*/seed_*/summary.json"),
                    *(campaign / "full").glob("*/seed_*/summary.json")])
    if len(paths) != 9:
        raise ValueError(f"expected 9 completed runs; found {len(paths)}")
    summaries, sources, diagnostics, validated = [], [], [], []
    reference_orders = {}
    source_sha = None
    common_protocol = None
    dataset = ROOT / "data/vCache_SemBenchmarkCombo/train.parquet"
    rows = pq.read_table(dataset, columns=["dataset_name", "ID_Set", "response_llama_3_8b"]).to_pylist()
    dataset_sha = sha256(dataset)
    for path in paths:
        summary = json.loads(path.read_text())
        method, seed = summary["method"], summary["seed"]
        directory = path.parent
        protocol = json.loads((directory / "manifest.json").read_text())
        if protocol["dataset_sha256"] != dataset_sha or protocol["limit"] != 0:
            raise ValueError("wrong snapshot or non-full run")
        comparable = {k: v for k, v in protocol.items() if k != "seeds"}
        if common_protocol is not None and comparable != common_protocol:
            raise ValueError("methods or seeds used different experiment settings")
        common_protocol = comparable
        if source_sha is not None and source_sha != protocol["source_sha256"]:
            raise ValueError("source code differed between runs")
        source_sha = protocol["source_sha256"]
        order = json.loads((directory / "order.json").read_text())
        if len(order) != len(rows) or sorted(order) != list(range(len(rows))):
            raise ValueError("order is not a complete dataset permutation")
        if seed in reference_orders and order != reference_orders[seed]:
            raise ValueError("methods saw different request orders")
        reference_orders[seed] = order
        events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
        if len(events) != len(rows):
            raise ValueError("event count differs from the full dataset")
        seen, admitted = set(), set()
        cached_classes = set()
        for position, (event, row_index) in enumerate(zip(events, order)):
            if event["position"] != position or event["row_index"] != row_index:
                raise ValueError("events differ from registered request order")
            row = rows[row_index]
            key = (row["dataset_name"], row["ID_Set"])
            if event["source"] != key[0] or event["class_id"] != key[1]:
                raise ValueError("event labels differ from input")
            if event["class_available_before_request"] != (key in cached_classes):
                raise ValueError("cached class availability is not causal")
            origin = event["origin_row_index"]
            if event["hit"] != (origin is not None):
                raise ValueError("HIT lacks a source answer")
            if origin is not None:
                if origin not in seen or origin not in admitted:
                    raise ValueError("HIT refers to an answer never revealed by a prior MISS")
                source = rows[origin]
                class_match = (source["dataset_name"], source["ID_Set"]) == key
                answer_match = source["response_llama_3_8b"].strip().casefold() == row["response_llama_3_8b"].strip().casefold()
                if event["class_match"] != class_match or event["answer_match"] != answer_match:
                    raise ValueError("HIT scoring differs from source answer provenance")
            else:
                cached_classes.add(key)
                admitted.add(row_index)
            promoted = event["promoted_origin_row_index"]
            if promoted is not None:
                if promoted not in seen or promoted not in admitted:
                    raise ValueError("promotion refers to an unrevealed answer")
                if method != "krites" or event["hit"] or position < protocol["krites_static_prefix_requests"]:
                    raise ValueError("promotion occurred outside authorized post-MISS feedback")
            seen.add(row_index)
        for metric, value in event_metrics(events).items():
            if summary[metric] != value:
                raise ValueError(f"cannot reconstruct metric {metric}")
        ledger = [json.loads(line) for line in (directory / "judge_calls.jsonl").read_text().splitlines()]
        starts = {item["key"] for item in ledger if item["kind"] == "start"}
        receipts = [item for item in ledger if item["kind"] == "receipt"]
        if starts != {r["key"] for r in receipts} or len(receipts) != len(starts):
            raise ValueError("judge ledger has incomplete or duplicate calls")
        if len(receipts) != summary["judge_calls"] or sum(e["judge_calls"] for e in events) != len(receipts):
            raise ValueError("judge call count does not reconcile")
        by_position = {}
        for receipt in receipts:
            if receipt["method"] != method or receipt["seed"] != seed:
                raise ValueError("judge receipt belongs to a different run")
            if receipt["model"] != protocol["online_judge"]["model"]:
                raise ValueError("judge response model differs from the protocol")
            by_position.setdefault(receipt["position"], []).append(receipt)
        for event in events:
            calls = by_position.pop(event["position"], [])
            if len(calls) != event["judge_calls"]:
                raise ValueError("judge calls attributed to the wrong request")
            for field, token_field in (("judge_input_tokens", "input_tokens"), ("judge_output_tokens", "output_tokens")):
                if event[field] != sum(call[token_field] for call in calls):
                    raise ValueError("judge tokens attributed to the wrong request")
        if by_position:
            raise ValueError("judge receipts refer to missing requests")
        for field, token_field in (("judge_input_tokens", "input_tokens"), ("judge_output_tokens", "output_tokens")):
            if summary[field] != sum(r[token_field] for r in receipts) or summary[field] != sum(e[field] for e in events):
                raise ValueError("judge token usage does not reconcile")
        unresolved = sum(r["verdict"] == "unresolved" for r in receipts)
        if summary["unresolved_judge_calls"] != unresolved:
            raise ValueError("unresolved judge accounting differs")
        if summary["promotions"] != sum(e["promoted_origin_row_index"] is not None for e in events):
            raise ValueError("promotion counts differ")
        summaries.append({k: v for k, v in summary.items() if not isinstance(v, dict)})
        for source, metrics in summary["by_source"].items():
            subset = [e for e in events if e["source"] == source]
            if metrics != event_metrics(subset):
                raise ValueError("source slice cannot be reconstructed")
            sources.append({"method": method, "seed": seed, "source": source, **metrics})
            hits = [e for e in subset if e["hit"]]
            diagnostics.append({"method": method, "seed": seed, "source": source,
                "class_correct_answer_different": sum(e["class_match"] and not e["answer_match"] for e in hits),
                "class_different_answer_same": sum(not e["class_match"] and e["answer_match"] for e in hits)})
        validated.append({"method": method, "seed": seed, "requests": len(events),
            "events_sha256": sha256(directory / "events.jsonl"),
            "judge_calls_sha256": sha256(directory / "judge_calls.jsonl")})
    if Counter((s["method"], s["seed"]) for s in summaries) != Counter((m, s) for m in METHODS for s in (42, 43, 44)):
        raise ValueError("missing or duplicate method/seed combinations")
    for filename, digest in source_sha.items():
        if sha256(campaign / "frozen_src" / filename) != digest:
            raise ValueError(f"source snapshot mismatch: {filename}")
    metrics = ["hit_rate", "class_hit_precision", "class_false_hit_rate", "classification_answer_hit_precision",
               "classification_replay_agreement", "judge_calls", "judge_input_tokens", "judge_output_tokens",
               "hits", "class_correct_hits", "class_incorrect_hits", "promotions", "cache_entries"]
    aggregate = []
    for method in METHODS:
        selected = [s for s in summaries if s["method"] == method]
        result = {"method": method, "seeds": len(selected), "requests_per_seed": len(rows)}
        for metric in metrics:
            values = [s[metric] for s in selected]
            result[metric + "_mean"] = statistics.mean(values)
            result[metric + "_std"] = statistics.stdev(values)
        aggregate.append(result)
    csv_rows(campaign / "per_seed.csv", summaries)
    csv_rows(campaign / "aggregate.csv", aggregate)
    csv_rows(campaign / "by_source.csv", sources)
    source_aggregate = []
    for method in METHODS:
        for source in sorted({s["source"] for s in sources}):
            selected = [s for s in sources if s["method"] == method and s["source"] == source]
            result = {"method": method, "source": source, "requests_per_seed": selected[0]["requests"]}
            for metric in ("hits", "hit_rate", "class_hit_precision", "class_false_hit_rate",
                           "answer_exact_hit_precision", "classification_replay_agreement"):
                values = [s[metric] for s in selected if s[metric] is not None]
                result[metric + "_mean"] = statistics.mean(values) if values else None
                result[metric + "_std"] = statistics.stdev(values) if len(values) > 1 else None
            source_aggregate.append(result)
    csv_rows(campaign / "by_source_aggregate.csv", source_aggregate)
    csv_rows(campaign / "label_answer_disagreements.csv", diagnostics)
    write_json(campaign / "aggregate.json", aggregate)
    write_json(campaign / "validation.json", {"status": "passed", "completed_runs": 9,
        "requests_per_run": len(rows), "total_replayed_requests": len(rows) * 9,
        "dataset_sha256": dataset_sha, "checks": ["full permutations", "identical orders per seed",
            "causal answer provenance", "cached class availability", "class and answer scoring",
            "source slices", "native promotion timing", "judge calls and token reconciliation",
            "frozen source hashes"], "runs": validated})
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    summarize(parser.parse_args().campaign.resolve())
