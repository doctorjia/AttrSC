"""Frozen trial expansion and complete-three-seed default/hindsight reporting."""

from itertools import product
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def config_id(parameters):
    return hashlib.sha256(canonical(parameters).encode()).hexdigest()[:12]


def expand_trials(protocol):
    jobs = []
    for method, config in protocol["methods"].items():
        keys = sorted(config["search_grid"])
        parameters = [{**config["parameters"], **dict(zip(keys, values))}
                      for values in product(*(config["search_grid"][key] for key in keys))]
        if len(parameters) > protocol["selection"]["max_configs_per_method"]:
            raise ValueError("search grid exceeds preregistered cap")
        if canonical(config["parameters"]) not in {canonical(p) for p in parameters}:
            raise ValueError("reference defaults must be in the frozen search grid")
        for params in parameters:
            identifier = config_id(params)
            for seed in protocol["stream"]["seeds"]:
                jobs.append({"id": f"{method}/{identifier}/seed_{seed}", "method": method,
                             "config_id": identifier, "parameters": params, "seed": seed,
                             "reference": params == config["parameters"]})
    methods = list(protocol["methods"])
    jobs.sort(key=lambda j: (not j["reference"], j["seed"], methods.index(j["method"]), canonical(j["parameters"])))
    return jobs


def summarize(manifest, results, *, queue=None, control=None, live=None):
    queue, control, live = queue or {}, control or {}, live or {}
    seeds = manifest["seeds"]
    population = manifest["query_count"]
    methods = {}
    total_costs = {}
    overheads = Counter()
    embedding_usage = {}
    completed = 0
    for method in manifest["methods"]:
        configurations = {}
        for job in manifest["jobs"]:
            if job["method"] != method:
                continue
            config = configurations.setdefault(job["config_id"], {"parameters": job["parameters"],
                        "reference": job["reference"], "seeds": {}, "complete": False})
            record = results.get(job["id"], {})
            summary = record.get("summary", {})
            valid = (record.get("status") == "complete" and summary.get("status") == "complete"
                     and summary.get("requests") == population and record.get("binding") == job.get("binding")
                     and record.get("accounting_complete", False))
            execution = queue.get("jobs", {}).get(job["id"], {})
            status = execution.get("status", record.get("status", "pending"))
            if status == "pending" and control.get("tuning_paused") and not job["reference"]:
                status = "paused"
            if valid:
                status = "complete"
            elif status == "complete":
                status = "accounting_incomplete"
            current = live.get(job["id"], {})
            config["seeds"][str(job["seed"])] = {"status": status,
                    "rankable": valid, "summary": summary,
                    "requests": current.get("requests", summary.get("requests", 0)),
                    "phase": current.get("phase"), "phase_details": current.get("phase_details", {}),
                    "last_error": record.get("cause", record.get("error")),
                    "attempts": execution.get("attempts", 0)}
            completed += valid
            for key in ("setup_seconds", "checkpoint_seconds", "private_scoring_embedding_calls",
                        "private_scoring_embedding_seconds", "total_attempt_seconds", "unknown_llm_calls"):
                overheads[key] += record.get(key, 0)
            for category, cost in record.get("physical_costs", summary.get("costs", {})).items():
                bucket = total_costs.setdefault(category, {})
                for key, value in cost.items():
                    bucket[key] = bucket.get(key, 0) + value
            for role, values in record.get("physical_embedding_service_usage", {}).items():
                embedding_usage.setdefault(role, Counter()).update(values)
        for config in configurations.values():
            config["state_counts"] = dict(Counter(s["status"] for s in config["seeds"].values()))
            config["complete"] = all(config["seeds"].get(str(seed), {}).get("rankable") for seed in seeds)
            if not config["complete"]:
                continue
            summaries = [config["seeds"][str(seed)]["summary"] for seed in seeds]
            metrics = ("correct_hits", "wrong_hits", "misses", "wrong_answers", "hits",
                       "net_correct_hit_token_savings", "training_seconds", "reindex_seconds", "gpu_seconds",
                       "training_steps", "verification_calls", "actual_extra_llm_tokens",
                       "online_latency_p50", "online_latency_p95", "serving_latency_p50", "serving_latency_p95")
            config["mean_std"] = {}
            for metric in metrics:
                values = [s.get(metric) for s in summaries]
                if all(v is not None and math.isfinite(v) for v in values):
                    config["mean_std"][metric] = {"mean": statistics.mean(values), "std": statistics.stdev(values)}
            errors = [s["wrong_hits"] / s["hits"] if s["hits"] else 0. for s in summaries]
            config["selection_error_mean"] = statistics.mean(errors)
            config["reported_wrong_hit_rates"] = [s["wrong_hits"] / s["hits"] if s["hits"] else None for s in summaries]
            config["feasible"] = config["selection_error_mean"] <= .02
        reference = next(value for value in configurations.values() if value["reference"])
        all_complete = all(c["complete"] for c in configurations.values())
        feasible = [(key, c) for key, c in configurations.items() if c["complete"] and c["feasible"]]
        ranked = sorted(feasible, key=lambda kv: (-kv[1]["mean_std"]["net_correct_hit_token_savings"]["mean"],
                          kv[1]["mean_std"]["gpu_seconds"]["mean"], canonical(kv[1]["parameters"])))
        # Never call a winner final when some preregistered trials are still pending/failed.
        selected = ranked[0][0] if all_complete and ranked else None
        points = [(key, c["selection_error_mean"], c["mean_std"]["net_correct_hit_token_savings"]["mean"],
                   c["mean_std"]["gpu_seconds"]["mean"]) for key, c in configurations.items() if c["complete"]]
        pareto = [a[0] for a in points if not any(b[1] <= a[1] and b[2] >= a[2] and b[3] <= a[3]
                  and (b[1] < a[1] or b[2] > a[2] or b[3] < a[3]) for b in points)]
        methods[method] = {"default": reference, "hindsight_label": "best_in_hindsight_not_unbiased_test",
                           "hindsight_status": "selected" if selected else "infeasible" if all_complete else "pending_complete_grid",
                           "selected_config_id": selected, "selected": configurations[selected] if selected else None,
                           "pareto_config_ids": pareto, "all_trials": configurations}
    return {"schema": 1, "protocol_sha256": manifest["protocol_sha256"], "query_count": population,
            "rankable_completed_runs": completed, "planned_runs": len(manifest["jobs"]),
            "status": "complete" if completed == len(manifest["jobs"]) else "running_or_incomplete",
            "methods": methods, "all_trial_physical_costs": total_costs,
            "post_repair_physical_embedding_service_usage": {k: dict(v) for k, v in embedding_usage.items()},
            "implementation_revisions": manifest.get("implementation_revisions", []),
            "execution_counts": dict(Counter(s["status"] for row in methods.values()
                       for config in row["all_trials"].values() for s in config["seeds"].values())),
            "tuning_paused": bool(control.get("tuning_paused")),
            "service_hold": control.get("service_hold"),
            "all_trial_preprocessing_evaluator_and_checkpoint_overheads": dict(overheads),
            "note": "Cold start included; zero-hit error is undefined in reports, zero for selection. "
                    "Std is sample standard deviation across seeds. Shared-server latency includes contention."}


def write_report(directory, manifest):
    from .checkpoint import atomic_json
    directory = Path(directory)
    results, live = {}, {}
    for job in manifest["jobs"]:
        path = directory / "runs" / job["id"] / "result.json"
        if path.exists():
            results[job["id"]] = json.loads(path.read_text())
        status_path = path.with_name("status.json")
        if status_path.exists():
            live[job["id"]] = json.loads(status_path.read_text())
    queue_path, control_path = directory / "queue.json", directory / "control.json"
    queue = json.loads(queue_path.read_text()) if queue_path.exists() else {}
    control = json.loads(control_path.read_text()) if control_path.exists() else {}
    report = summarize(manifest, results, queue=queue, control=control, live=live)
    atomic_json(directory / "report.json", report)
    lines = ["# AnswerReuse-Arena Streaming v2 正式评测", "",
             f"已完成且可汇总：{report['rankable_completed_runs']} / {report['planned_runs']} 次完整运行。", "",
             f"执行状态：{report['execution_counts']}；调参{'已暂停' if report['tuning_paused'] else '未暂停'}。", "",
             "默认参数与事后最优分别列示；不足三个完整种子的结果不用于选优。", "",
             "| 方法 | 默认参数（三种子） | 事后最优 |", "| --- | --- | --- |"]
    for method, row in report["methods"].items():
        default = row["default"]
        value = (f"净正确命中 token 节省 {default['mean_std']['net_correct_hit_token_savings']['mean']:.1f}"
                 if default["complete"] else "；".join(
                     f"{ {'failed':'失败','running':'运行中','pending':'待运行','paused':'暂停','interrupted':'已保存断点','accounting_incomplete':'成本不完整'}.get(k,k)} {n}"
                     for k, n in default["state_counts"].items()))
        selected = row["selected_config_id"] or ("无可行配置" if row["hindsight_status"] == "infeasible" else "等待完整网格")
        if report["tuning_paused"] and row["selected_config_id"] is None:
            selected = "调参已暂停"
        lines.append(f"| {method} | {value} | {selected} |")
    lines += ["", "默认参数各种子的进度与错误：", "",
              "| 方法 | seed | 状态 | 已计分查询 | 最近阶段 / 最近一次错误 |",
              "| --- | --- | --- | ---: | --- |"]
    for method, row in report["methods"].items():
        for seed, item in row["default"]["seeds"].items():
            detail = (item.get("last_error") if item["status"] == "failed" else
                      str(item.get("phase_details") or item.get("phase") or ""))
            detail = (detail or "").replace("|", "/").replace("\n", " ")[:220]
            lines.append(f"| {method} | {seed} | {item['status']} | {item['requests']} | {detail} |")
    lines += ["", "事后最优标签：`best_in_hindsight_not_unbiased_test`。完整参数、三种子均值/标准差、",
              "全部 trial 的实际成本与 Pareto 配置见同目录 `report.json`。", ""]
    temp = directory / "report.md.tmp"
    temp.write_text("\n".join(lines))
    temp.replace(directory / "report.md")
    return report
