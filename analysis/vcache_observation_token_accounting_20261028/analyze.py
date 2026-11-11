"""Read-only audit of recorded vCache token accounts; no judge estimates or calls.

Run: python analysis/vcache_observation_token_accounting_20261028/analyze.py
All savings retain the experiment's counterfactual canonical-token definition.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CAMPAIGN = ROOT / "results/attrsc_lmarena_streaming_v2/p5_formal"
GATES = (1, 2, 4, 8, 16)


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    manifest = read_json(CAMPAIGN / "campaign.json")
    queue = read_json(CAMPAIGN / "queue.json")
    files = {str(CAMPAIGN / "campaign.json"), str(CAMPAIGN / "queue.json")}
    inventory, runs, cuts, hit_bins, preview, cumulative = [], [], [], [], [], []
    checks = []
    for job in manifest["jobs"]:
        if job["method"] != "vcache" or job["parameters"]["min_real_observations"] not in GATES:
            continue
        directory = CAMPAIGN / "runs" / job["id"]
        result_path = directory / "result.json"
        result = read_json(result_path) if result_path.exists() else {}
        summary = result.get("summary", {})
        minimum = job["parameters"]["min_real_observations"]
        inventory.append({"job_id": job["id"], "gate": minimum,
                          "delta": job["parameters"]["delta"], "seed": job["seed"],
                          "queue_status": queue["jobs"][job["id"]]["status"],
                          "result_status": result.get("status", "absent"),
                          "recorded_requests": summary.get("requests", 0)})
        if not summary.get("requests"):
            continue
        assert result["accounting_complete"] is True
        events_path = directory / "events.jsonl"
        billing_path = directory / "billing.jsonl"
        files.update(map(str, (result_path, events_path, billing_path)))
        # Empty durable LLM billing and no token-bearing physical cost categories
        # independently establish that recorded extra generative LLM usage is zero.
        assert billing_path.read_text().strip() == ""
        physical_tokens = sum(c.get("input_tokens", 0) + c.get("output_tokens", 0)
                              for c in result["physical_costs"].values())
        assert physical_tokens == summary["actual_extra_llm_tokens"] == 0
        entries = []
        totals, bins = Counter(), {}
        before = Counter()
        cutoff_rows = {m: Counter() for m in GATES}
        for line in events_path.open():
            event = json.loads(line)
            assert event["position"] == totals["requests"]
            totals["requests"] += 1
            key = event["candidate_entry_id"]
            entry_id = int(key.split(":")[1]) if key is not None else None
            n = entries[entry_id] if entry_id is not None else None
            input_tokens = event["baseline_estimate"]["input_tokens"]
            output_tokens = event["baseline_estimate"]["output_tokens"]
            tokens = input_tokens + output_tokens
            hit = event["kind"] == "hit"
            correct = bool(event["score"]["equivalent"])
            totals["hits" if hit else "misses"] += 1
            totals["baseline_input_tokens"] += input_tokens
            totals["baseline_output_tokens"] += output_tokens
            if hit:
                assert n is not None and n >= minimum
                totals["correct_hits" if correct else "wrong_hits"] += 1
                totals["gross_avoided_tokens"] += tokens
                totals["correct_hit_avoided_tokens"] += tokens if correct else 0
                b = bins.setdefault(n, Counter())
                b["hits"] += 1
                b["gross_avoided_tokens"] += tokens
                b["correct_hit_avoided_tokens"] += tokens if correct else 0
                b["correct_input_tokens"] += input_tokens if correct else 0
                b["correct_output_tokens"] += output_tokens if correct else 0
                for m in GATES:
                    if n < m:
                        cutoff_rows[m]["observed_hits_before_cutoff"] += 1
                        cutoff_rows[m]["gross_avoided_before_cutoff"] += tokens
                        cutoff_rows[m]["correct_avoided_before_cutoff"] += tokens if correct else 0
            else:
                totals["estimated_miss_generation_tokens"] += tokens
            observed = event["feedback_reason"] == "miss" and entry_id is not None
            if observed:
                totals["real_observations"] += 1
                if n < minimum:
                    before["observations"] += 1
                    before["miss_generation_input_tokens"] += input_tokens
                    before["miss_generation_output_tokens"] += output_tokens
                for m in GATES:
                    if n < m:
                        cutoff_rows[m]["observations_before_cutoff"] += 1
                entries[entry_id] += 1
            assert event["real_observations"] == int(observed)
            admissions = event["report"]["admissions"]
            assert admissions in (0, 1)
            entries.extend([0] * admissions)
            assert sum(c["input_tokens"] + c["output_tokens"] for c in event["costs"]) == 0
            if job["seed"] == 42 and minimum == 4 and len(preview) < 5:
                preview.append({"position": event["position"], "candidate_entry_id": key,
                                "prior_real_observations": n, "kind": event["kind"],
                                "baseline_input_tokens": input_tokens,
                                "baseline_output_tokens": output_tokens,
                                "recorded_extra_llm_tokens": 0})
            if job["seed"] == 42 and minimum == 4 and (
                    totals["requests"] % 1000 == 0 or totals["requests"] == summary["requests"]):
                cumulative.append({"requests": totals["requests"],
                                   "gross_avoided_tokens": totals["gross_avoided_tokens"],
                                   "correct_hit_avoided_tokens": totals["correct_hit_avoided_tokens"],
                                   "actual_judge_tokens": 0})
        for metric in ("requests", "hits", "misses", "correct_hits", "wrong_hits", "real_observations",
                       "gross_avoided_tokens", "correct_hit_avoided_tokens", "estimated_miss_generation_tokens"):
            assert totals[metric] == summary[metric], (job["id"], metric)
        assert totals["baseline_input_tokens"] == summary["estimated_baseline_input_tokens"]
        assert totals["baseline_output_tokens"] == summary["estimated_baseline_output_tokens"]
        assert totals["gross_avoided_tokens"] + totals["estimated_miss_generation_tokens"] == (
            totals["baseline_input_tokens"] + totals["baseline_output_tokens"])
        assert len(entries) == summary["entry_admissions"]
        assert sum(entries) == totals["real_observations"]
        assert before["observations"] == sum(min(n, minimum) for n in entries)
        assert all(n >= minimum for n in bins)
        row = {"job_id": job["id"], "gate": minimum, "delta": job["parameters"]["delta"],
               "seed": job["seed"], "status": result["status"], "requests": totals["requests"],
               "pre_gate_feedback_observations": before["observations"],
               "entries_reached_gate": sum(n >= minimum for n in entries),
               "pre_gate_actual_judge_tokens": 0, "pre_gate_avoided_tokens": 0,
               "all_actual_extra_llm_tokens": physical_tokens,
               "semantic_judge_calls": summary["semantic_judge_calls"],
               "hits": totals["hits"], "correct_hits": totals["correct_hits"],
               "wrong_hits": totals["wrong_hits"],
               "gross_avoided_tokens": totals["gross_avoided_tokens"],
               "correct_hit_avoided_tokens": totals["correct_hit_avoided_tokens"],
               "correct_input_tokens": sum(b["correct_input_tokens"] for b in bins.values()),
               "correct_output_tokens": sum(b["correct_output_tokens"] for b in bins.values()),
               "pre_gate_estimated_miss_generation_input_tokens": before["miss_generation_input_tokens"],
               "pre_gate_estimated_miss_generation_output_tokens": before["miss_generation_output_tokens"]}
        runs.append(row)
        for m, c in cutoff_rows.items():
            assert c["observations_before_cutoff"] == sum(min(n, m) for n in entries)
            cuts.append({"job_id": job["id"], "actual_gate": minimum, "count_cutoff_not_policy": m,
                         **{k: c[k] for k in ("observations_before_cutoff", "observed_hits_before_cutoff",
                                               "gross_avoided_before_cutoff", "correct_avoided_before_cutoff")}})
        hit_bins.extend({"job_id": job["id"], "prior_real_observations": n, **b}
                        for n, b in sorted(bins.items()))
        checks.append({"job_id": job["id"], "events_reconcile_with_result": True,
                       "billing_empty_and_physical_llm_tokens_zero": True,
                       "all_hits_at_or_above_actual_gate": True,
                       "feedback_count_matches_sum_min_per_entry": True})
    definitions = {
        "source_scope": "Only this streaming-v2 campaign; no historical-vCache substitute, model calls, or hypothetical judge-token estimates.",
        "pre_gate": "Candidate entry prior real-observation count < the actual configured minimum; includes the observation that reaches the minimum.",
        "extra_llm_tokens": "Recorded generative construction/verification/judge input+output tokens; excludes embedding token counts and CPU/GPU work.",
        "savings": "Recorded canonical-replay counterfactual input+output tokens, not measured invoice differences. Correct savings exclude wrong hits.",
        "cutoff_table": "Descriptive cuts of each original run; count cutoffs are not alternate-policy outcomes.",
        "missing": "No positive-length trajectory exists for gates 2, 8, or 16. Missing metrics are unavailable, not zero.",
        "incomplete": "Seed 43 is a stopped prefix, seed 44 a failed prefix, and gate 1 a stopped 212-query tuning prefix. Never treat these as complete comparable runs."}
    result = {"generated_at": datetime.now(timezone.utc).isoformat(), "definitions": definitions,
              "runs": runs, "validation": checks,
              "sources": [{"path": f, "sha256": sha256(Path(f))} for f in sorted(files)]}
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    write_csv("run_inventory.csv", inventory)
    write_csv("actual_token_accounts.csv", runs)
    write_csv("observation_cutoffs_not_policy_results.csv", cuts)
    write_csv("hit_observation_bins.csv", hit_bins)
    write_csv("source_preview.csv", preview)
    write_csv("seed42_cumulative.csv", cumulative)
    print(json.dumps({"runs": runs, "validation_count": len(checks)}, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
