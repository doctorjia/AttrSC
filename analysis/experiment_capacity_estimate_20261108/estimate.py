"""Read existing receipts/traces and estimate capacity; never run an experiment.

This is a planning model, not a confidence interval or a throughput benchmark.
The seven-method scope excludes GenCache. External workloads and formal audit
sample sizes are not frozen, so a complete-campaign ETA cannot be computed.
"""
import collections
import csv
import datetime as dt
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CAMPAIGN = ROOT / "results/attrsc_lmarena_paper_ai_audit_v2"
DATA = ROOT / "results/attrsc_lmarena_paper_v1/data"


def read(path):
    return json.loads(path.read_text())


def main():
    split = read(DATA / "split_manifest.json")["request_counts"]
    ncal, ntest = split["calibration"], split["test"]
    measurements = {}
    for controller in ("controller_v1", "controller_active7_v1"):
        for path in (CAMPAIGN / "m3" / controller / "diagnostics").glob("*-receipt.json"):
            receipt = read(path)
            command = receipt["command"]
            method = command[command.index("--method") + 1]
            measurements[method] = {"wall_seconds": receipt["wall_seconds"], "path": str(path)}

    rows, details = [], {}
    elapsed_hours = 0.0
    for method in ("gptcache", "filtered_gptcache", "cortex", "krites", "vcache", "mvr_cache_online"):
        run = next((CAMPAIGN / "calibration" / method).glob("*/seed-142"))
        result = read(run / "result.json")
        if result["status"] == "COMPLETE":
            committed = result["cursor"]
        else:
            # Use only the checkpoint-committed prefix of the live trace.
            generation = read(run / "checkpoints/current.json")["generation"]
            committed = int(generation.split("-")[1])
        bins = collections.defaultdict(collections.Counter)
        totals = collections.Counter()
        with (run / "trace.jsonl").open() as stream:
            for line in stream:
                event = json.loads(line)
                if event["position"] >= committed:
                    break
                bucket = bins[event["position"] // 1000]
                bucket["n"] += 1
                for phase in ("audit_hash_seconds", "online_seconds"):
                    bucket[phase] += event[phase]
                    totals[phase] += event[phase]

        fits = {}
        for phase in totals:
            full = [(i, b) for i, b in bins.items() if b["n"] == 1000][-4:]
            x = [i * 1000 + 499.5 for i, b in full]
            y = [b[phase] / b["n"] for i, b in full]
            slope, intercept = np.polyfit(x, y, 1)
            # Nonnegative slope prevents an unphysical negative extrapolation.
            slope, intercept = max(0.0, float(slope)), max(0.0, float(intercept))
            fits[phase] = {"seconds_per_event_intercept": intercept,
                           "seconds_per_event_position_slope": slope}

        def forecast(n):
            return sum(f["seconds_per_event_intercept"] * n
                       + f["seconds_per_event_position_slope"] * n * n / 2
                       for f in fits.values()) / 3600 * 1.03

        measured = measurements.get(method)
        calibration_hours = measured["wall_seconds"] / 3600 if measured else forecast(ncal)
        elapsed_hours += measured["wall_seconds"] / 3600 if measured else sum(totals.values()) / 3600
        rows.append({"method": method, "committed_events": committed,
                     "calibration_hours": calibration_hours,
                     "calibration_basis": "measured_complete" if measured else "partial_trace_growth_fit",
                     "test_hours_growth_scenario": forecast(ntest),
                     "completed_trace_hash_hours": totals["audit_hash_seconds"] / 3600})
        details[method] = {"run": str(run), "receipt": measured, "fits": fits,
                           "bins": {str(k): dict(v) for k, v in bins.items()}}

    proxy = next(r for r in rows if r["method"] == "filtered_gptcache")
    rows.append({**proxy, "method": "attrsc", "committed_events": 0,
                 "calibration_basis": "filtered_gptcache_proxy_not_measured_full_AttrSC",
                 "completed_trace_hash_hours": None})
    calibration_days = (sum(r["calibration_hours"] * 36 for r in rows) - elapsed_hours) / 24
    tests_21 = sum(r["test_hours_growth_scenario"] * 3 for r in rows) / 24
    tests_63 = tests_21 * 3

    pilot = read(CAMPAIGN / "pilot_139_with_web/budget.json")
    pilot_reg = read(CAMPAIGN / "pilot_139_with_web/registration.json")
    pilot_status = read(CAMPAIGN / "pilot_139_with_web/status.json")
    duration = (dt.datetime.fromisoformat(pilot_status["at_hkt"])
                - dt.datetime.fromisoformat(pilot_reg["created_at_hkt"])).total_seconds()
    qwen_s = read(CAMPAIGN / "pilot_139/local-judge-diagnostics/primary_judge-receipt.json")["wall_seconds"] / 139
    llama_s = read(CAMPAIGN / "pilot_139/local-judge-diagnostics/secondary_judge-receipt.json")["wall_seconds"] / 139
    summary = {
        "as_of_hkt": dt.datetime.now(ZoneInfo("Asia/Hong_Kong")).isoformat(),
        "scope": "active seven methods, GenCache excluded",
        "hardware_observed": {"gpu": "1 x Tesla V100-SXM2-32GB", "vcpus": 8, "ram_gib": 38},
        "n_calibration": ncal, "n_test": ntest, "calibration_trajectories": 252,
        "test_distinct_trajectories_scenarios": [21, 63],
        "raw_calibration_remaining_days_central": calibration_days,
        "raw_calibration_planning_range_days": [45, 70],
        "raw_test_days_if_one_selected_config_per_method": tests_21,
        "raw_test_days_if_three_distinct_selected_configs_per_method": tests_63,
        "raw_E1_E2_days_scenarios": [calibration_days + tests_21, calibration_days + tests_63],
        "clone_current_single_worker_server_24h_work_volume_only": {
            "E1_servers": math.ceil(calibration_days),
            "E1_E2_servers": [math.ceil(calibration_days + tests_21), math.ceil(calibration_days + tests_63)],
            "warning": "Each cloned server has one V100, but these are NOT minimum GPU counts or feasible 24h schedules. Sequential critical paths exceed 24h. GPU active utilization is not measured by this model."
        },
        "audit_rates": {
            "Terra_pilot_unique_tasks": 139, "Terra_pilot_concurrency": 2,
            "Terra_pilot_wall_minutes": duration / 60,
            "Terra_unique_tasks_per_day_at_measured_rate": 139 * 86400 / duration,
            "Terra_total_tokens_per_unique_task": pilot["tokens_per_unique_task"],
            "Qwen_seconds_per_unique_task": qwen_s, "Llama_seconds_per_sampled_task": llama_s,
            "local_judge_hours_formula": f"({qwen_s:.4f} * Qwen_unique_tasks + {llama_s:.4f} * audit_sample_tasks) / 3600"
        },
        "assumptions_and_limits": [
            "Assume all seven methods have eligible operating points. Infeasible points can reduce test work.",
            "One observed config/order per completed method; thresholds and other orders can differ substantially.",
            "AttrSC full-flow timing is proxied by Filtered GPTCache; short live probes are comparable, but no full formal AttrSC run is complete.",
            "Test timing extrapolates separate hash and online per-event trends from the last four complete 1000-event calibration bins; adds 3 percent setup/checkpoint/export allowance. No formal test timing is measured.",
            "Future cache growth, training caps, feedback volume, memory and configuration effects can invalidate extrapolation. Ranges are planning scenarios, not confidence intervals.",
            "E3/E4/E5/E6/E7/E8/E9, formal offline judgments, Terra sampling, statistical acceptance, reports, failures and engineering are excluded from E1/E2 totals.",
            "E9 workload sizes and formal audit quotas are unfrozen. Complete campaign ETA and minimum one-day hardware cannot be established.",
            "Current controller runs exactly one trajectory at a time. Cross-run distributed scheduling would require engineering and equivalence checks.",
            "Per-trajectory request ordering and calibration-to-selection-to-test dependencies must be preserved.",
            "Terra is hosted; adding local GPUs does not increase its account concurrency or quota. Pilot scaling does not guarantee sustained service throughput."
        ],
        "methods": rows,
        "trace_timing_details": details,
    }
    (OUT / "estimate.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    with (OUT / "method_timing.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({k: v for k, v in summary.items() if k not in {"trace_timing_details", "assumptions_and_limits", "methods"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
