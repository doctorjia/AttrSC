"""Reproduce planning arithmetic; does not run models or change experiment plans.

All proposed workload sizes and throughput values are scenarios, not measurements.
Run from any directory: python /root/AttrSC/analysis/experiment_efficiency_plan_20261111/budget.py
"""
from pathlib import Path
import hashlib
import json
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("budget.json")


def read(relative):
    return json.loads((ROOT / relative).read_text())


def record(relative):
    path = ROOT / relative
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return {"path": str(path), "sha256": h.hexdigest()}


status_path = "results/attrsc_lmarena_paper_ai_audit_v2_capacity1000_v1/status.json"
status = read(status_path)
plan_path = str(Path(status_path).parent / status["restart_plan"])
plan = read(plan_path)
assert len(plan["jobs"]) == 288
assert plan["workload"]["formal_test_events_max"] == 72 * 34030
assert "E8" not in status["active_experiments"]

historical_path = "analysis/table_vi_current_statistics_20261108/cost_latency.json"
hash_costs = []
for item in read(historical_path)["records"]:
    row = item["row"]
    hash_costs.append({
        "method": row["method"],
        "wall_hours": row["runner_wall_seconds"] / 3600,
        "hash_hours": row["audit_hash_sum_seconds"] / 3600,
        "hash_fraction": row["audit_hash_sum_seconds"] / row["runner_wall_seconds"],
    })

mvr_rows, mvr_sources = [], []
for config in ("04d484f16640", "137cc8d5a909"):
    base = f"results/attrsc_lmarena_paper_ai_audit_v2/calibration/mvr_cache_online/{config}/seed-142"
    result = read(base + "/result.json")
    assert result["status"] == "COMPLETE" and result["cursor"] == 8542
    assert result["diagnostics"]["capacity"] is None
    totals, categories = Counter(), Counter()
    with (ROOT / base / "trace.jsonl").open() as f:
        for line in f:
            event = json.loads(line)
            if event["position"] >= result["cursor"]:
                break
            totals["events"] += 1
            for key in ("online_seconds", "audit_hash_seconds"):
                totals[key] += event[key]
            for cost in event["costs"]:
                categories[cost["category"]] += cost.get("seconds", 0)
    mvr_rows.append({
        "config_id": config, "events": totals["events"], "capacity": None,
        "event_phase_hours": (totals["online_seconds"] + totals["audit_hash_seconds"]) / 3600,
        "hash_hours": totals["audit_hash_seconds"] / 3600,
        "category_hours": {k: v / 3600 for k, v in categories.items()},
        "training_updates": len(result["diagnostics"]["training_updates"]),
        "training_hours_times_36_scenario": categories["training"] / 3600 * 36,
    })
    mvr_sources.extend([record(base + "/result.json"), record(base + "/trace.jsonl")])

# Historical SemCache row count and proposed external sample sizes; NOT a frozen frame.
n_semcache, n_external_1, n_external_2 = 63796, 10000, 10000
events = {
    "E1": 288 * 8542, "E2_max": 72 * 34030,
    "E3_scenario": 24 * n_semcache, "E6_max": 12 * 34030,
    "E7_max": 12 * 34030, "E9_scenario": 24 * (n_external_1 + n_external_2),
}
execution_hours = 108
mvr_event_scenario = 36 * 8542 + 9 * 34030 + 3 * n_semcache + 3 * (n_external_1 + n_external_2)
judge_scenarios = []
for count in (100000, 500000, 1000000):
    for concurrency in (16, 32, 64):
        judge_scenarios.append({
            "unique_tasks": count, "assumed_mean_seconds": 4,
            "configured_concurrency": concurrency, "assumed_effective_fraction": .7,
            "hours": count * 4 / (concurrency * .7) / 3600,
            "peak_usd_no_prompt_cache": count * (1500 * .30 + 200 * 1.20) / 1e6,
            "peak_usd_with_20pct_usage_allowance": count * (1500 * .30 + 200 * 1.20) / 1e6 * 1.2,
        })
rates = read("analysis/experiment_capacity_estimate_20261108/estimate.json")["audit_rates"]
terra = []
for count in (5000, 10000, 12000):
    terra.append({
        "unique_tasks_scenario": count,
        "hours_at_historical_two_worker_rate": count / rates["Terra_unique_tasks_per_day_at_measured_rate"] * 24,
        "total_tokens_at_historical_rate": count * rates["Terra_total_tokens_per_unique_task"],
        "llama_hours_at_historical_serial_rate": count * rates["Llama_seconds_per_sampled_task"] / 3600,
        "currency_cost": None,
    })

report = {
    "status": "PLANNING_ONLY_NOT_BENCHMARKED_NOT_A_COMPLETION_GUARANTEE",
    "planning_date_hkt": "2026-11-11",
    "frozen_plan_id": plan["plan_id"],
    "scope": {"methods": 8, "calibration_trajectories": 288, "test_trajectories_max": 72,
              "logical_trajectories_max": 456, "tables": 9, "figures": 1},
    "hardware": {"gpu": "Tesla V100-SXM2-32GB", "vcpus": 8, "ram_gib_approx": 38},
    "historical_unbounded_hash_costs": hash_costs,
    "historical_unbounded_mvr": mvr_rows,
    "workload_scenario": {"semcache_n_unverified_historical_count": n_semcache,
                          "external_n_each_proposed_not_frozen": 10000,
                          "events": events, "total_replay_events": sum(events.values()),
                          "excludes": ["E0 reference exposure", "E4 historical directed pairs", "E5 snapshot lookups", "offline audit tasks"]},
    "deadline_budgets_not_estimates": {
        "engineering_hours": 24, "execution_hours": execution_hours,
        "statistics_and_delivery_hours": 12, "contingency_hours": 24,
        "total_hours": 168, "required_aggregate_replay_events_per_second": sum(events.values()) / execution_hours / 3600,
        "mvr_events_scenario": mvr_event_scenario, "mvr_lane_budget_hours": 86,
        "mvr_required_mean_seconds_per_event": 86 * 3600 / mvr_event_scenario,
        "other_gpu_windows_hours": 22,
    },
    "api_judge_scenarios": judge_scenarios,
    "api_assumptions": {"input_tokens_per_task": 1500, "output_tokens_per_task": 200,
                        "peak_input_usd_per_million": .30, "peak_output_usd_per_million": 1.20,
                        "model": "deepseek-flash", "price_source": "https://api-docs.deepseek.com/quick_start/pricing/",
                        "online_calls_excluded_from_judge_scenarios": True,
                        "example_online_100k_calls_5000_input_800_output_peak_usd": 100000 * (5000 * .30 + 800 * 1.20) / 1e6},
    "terra_scenarios_not_prescribed_sample_sizes": terra,
    "sources": [record(status_path), record(plan_path), record(historical_path),
                record("analysis/experiment_capacity_estimate_20261108/estimate.json"), *mvr_sources],
    "limits": [
        "No capacity-1000 accelerated full trajectory or DeepSeek latency measured in this planning task.",
        "Historical event-phase and category times are not isolated GPU service-time measurements.",
        "External sample sizes, SemCache eligibility, audit precision and final deduplicated task counts require freezing.",
        "Do not multiply microbenchmark speedups, assumed concurrency and hash savings together.",
        "The resource and phase dependency schedule must both fit; aggregate throughput alone is insufficient.",
    ],
}
assert sum(report["deadline_budgets_not_estimates"][k] for k in (
    "engineering_hours", "execution_hours", "statistics_and_delivery_hours", "contingency_hours")) == 168
OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"output": str(OUT), "replay_events_scenario": sum(events.values()),
                  "mvr_event_scenario": mvr_event_scenario,
                  "required_aggregate_events_per_second": sum(events.values()) / execution_hours / 3600,
                  "status": report["status"]}, ensure_ascii=False))
