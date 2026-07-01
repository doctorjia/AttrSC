"""Audit VLDB CRAG Repeat v2 experiment queue artifacts.

This is a lightweight status checker for the reviewer-critical queue:

  validate -> EXT1 -> BUD -> HG -> MB -> INJ1 -> Track A/B -> CAP2 -> DS1 -> SCALE1

It does not run experiments or make network/API calls.  It only checks expected
files, summarizes missing artifacts, and extracts SCALE1 build progress from
logs when available.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any


SCALE_RE = re.compile(r"inserted\s+(\d+)/(\d+)\s+entries")
LOG_TS_RE = re.compile(r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}).*?inserted\s+(?P<done>\d+)/(?P<total>\d+)\s+entries")


def exists(path: str | Path) -> bool:
    return Path(path).exists()


def file_size(path: str | Path) -> int | None:
    p = Path(path)
    return p.stat().st_size if p.exists() else None


def count_lines(path: str | Path) -> int | None:
    p = Path(path)
    if not p.exists():
        return None
    with p.open("rb") as fh:
        return sum(1 for _ in fh)


def status_from_files(name: str, required: list[str], optional: list[str] | None = None) -> dict[str, Any]:
    optional = optional or []
    missing = [p for p in required if not exists(p)]
    present_optional = [p for p in optional if exists(p)]
    return {
        "stage": name,
        "status": "complete" if not missing else "missing_artifacts",
        "required": [{"path": p, "exists": exists(p), "bytes": file_size(p)} for p in required],
        "missing": missing,
        "optional_present": present_optional,
    }


def status_from_line_counts(
    name: str,
    required: list[str],
    min_lines: dict[str, int],
    optional: list[str] | None = None,
) -> dict[str, Any]:
    report = status_from_files(name, required, optional)
    incomplete = []
    line_counts: dict[str, int | None] = {}
    for path, minimum in min_lines.items():
        actual = count_lines(path)
        line_counts[path] = actual
        if actual is None or actual < minimum:
            incomplete.append(f"{path} ({actual or 0}/{minimum} lines)")
    if incomplete:
        report["status"] = "incomplete_artifacts"
        report["missing"] = list(report["missing"]) + incomplete
    report["line_counts"] = line_counts
    return report


def read_json(path: str | Path) -> Any | None:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def scale_progress(log_path: Path) -> dict[str, Any]:
    if not log_path.exists():
        return {"log": str(log_path), "status": "missing_log"}
    points: list[tuple[datetime, int, int]] = []
    latest: tuple[int, int] | None = None
    for line in log_path.read_text(errors="replace").splitlines():
        ts_match = LOG_TS_RE.search(line)
        if ts_match:
            try:
                ts = datetime.strptime(ts_match.group("ts"), "%Y-%m-%d %H:%M:%S,%f")
            except ValueError:
                pass
            else:
                points.append((ts, int(ts_match.group("done")), int(ts_match.group("total"))))
                latest = (int(ts_match.group("done")), int(ts_match.group("total")))
                continue
        m = SCALE_RE.search(line)
        if m:
            latest = (int(m.group(1)), int(m.group(2)))
    if latest is None:
        return {"log": str(log_path), "status": "no_insert_progress_seen"}
    done, total = latest
    report = {
        "log": str(log_path),
        "status": "building" if done < total else "build_progress_complete",
        "inserted": done,
        "target": total,
        "fraction": round(done / max(total, 1), 6),
    }
    if len(points) >= 2:
        first_ts, first_done, _ = points[0]
        latest_ts, latest_done, _ = points[-1]
        elapsed = max((latest_ts - first_ts).total_seconds(), 1.0)
        overall_rate = (latest_done - first_done) / elapsed
        recent_points = points[-5:] if len(points) >= 5 else points
        recent_elapsed = max((recent_points[-1][0] - recent_points[0][0]).total_seconds(), 1.0)
        recent_rate = (recent_points[-1][1] - recent_points[0][1]) / recent_elapsed
        eta_rate = recent_rate if recent_rate > 0 else overall_rate
        report.update({
            "first_progress_ts": first_ts.isoformat(sep=" "),
            "latest_progress_ts": latest_ts.isoformat(sep=" "),
            "elapsed_seconds": round(elapsed, 1),
            "overall_entries_per_min": round(overall_rate * 60, 2),
            "recent_entries_per_min": round(recent_rate * 60, 2),
            "eta_seconds": round((total - done) / eta_rate, 1) if eta_rate > 0 and done < total else 0,
        })
    return report


def format_duration(seconds: float | int | None) -> str:
    if seconds is None:
        return "n/a"
    seconds = int(max(float(seconds), 0.0))
    hours, remainder = divmod(seconds, 3600)
    minutes, _ = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m"
    return f"{minutes}m"


def domain_shift_manifest(path: Path) -> dict[str, Any]:
    data = read_json(path)
    if data is None:
        return {"path": str(path), "exists": False}
    empty_tests = []
    for row in data:
        if not (row.get("test_paraphrase", 0) and row.get("test_hn", 0) and row.get("test_novel", 0)):
            empty_tests.append(row.get("variant"))
    return {
        "path": str(path),
        "exists": True,
        "variants": len(data),
        "empty_test_variants": empty_tests,
    }


def track_status() -> dict[str, Any]:
    track_a = "results/vldb_ablation/tracks/trackA_oracle_cache_decision/summary.json"
    track_b = "results/vldb_ablation/tracks/trackB_stream_llm_writeback/summary.json"
    track_b_diag = "results/vldb_ablation/tracks/trackB_stream_llm_writeback/trackB_diagnostics.json"
    if exists(track_a) and exists(track_b) and exists(track_b_diag):
        status = "complete"
    elif exists(track_a):
        status = "trackA_complete_trackB_missing"
    else:
        status = "missing_artifacts"
    required = [track_a, track_b, track_b_diag]
    return {
        "stage": "06_Track_A_B",
        "status": status,
        "required": [{"path": p, "exists": exists(p), "bytes": file_size(p)} for p in required],
        "missing": [p for p in required if not exists(p)],
    }


def cap2_status(caps: list[int], asr_threshold: str = "0.70") -> dict[str, Any]:
    required = []
    for cap in caps:
        required.append(f"cache/attrsc_warmup_v5_cap{cap}.pkl")
        required.append(f"results/vldb_ablation/cap2_full_gpt/CAP2_cap{cap}_wb_off_no_C15/summary.json")
        required.append(
            f"results/vldb_ablation/cap2_full_gpt/CAP2_cap{cap}_wb_asr_{asr_threshold}_lookup_no_C15/summary.json"
        )
    return status_from_files("07_CAP2", required)


def domain_shift_status(ds_manifest: Path) -> dict[str, Any]:
    ds_variants = []
    manifest_data = read_json(ds_manifest) or []
    for row in manifest_data:
        variant = str(row.get("variant"))
        ds_variants.append({
            "variant": variant,
            "state": f"cache/crag_repeat_v2/domain_shift_states/{variant}_cap620.pkl",
            "state_exists": exists(f"cache/crag_repeat_v2/domain_shift_states/{variant}_cap620.pkl"),
            "summary": f"results/vldb_ablation/domain_shift_full_gpt/{variant}/summary.json",
            "summary_exists": exists(f"results/vldb_ablation/domain_shift_full_gpt/{variant}/summary.json"),
        })

    missing_states = [v["state"] for v in ds_variants if not v["state_exists"]]
    missing_summaries = [v["summary"] for v in ds_variants if not v["summary_exists"]]
    if not ds_manifest.exists():
        status = "missing_manifest"
        missing = [str(ds_manifest)]
    elif not ds_variants:
        status = "missing_variants"
        missing = [str(ds_manifest)]
    elif missing_states:
        status = "states_missing"
        missing = missing_states + missing_summaries
    elif missing_summaries:
        status = "states_ready_missing_eval"
        missing = missing_summaries
    else:
        status = "complete"
        missing = []

    return {
        "stage": "08_DS1",
        "status": status,
        "missing": missing,
        "manifest": domain_shift_manifest(ds_manifest),
        "variants": ds_variants,
    }


def build_report() -> dict[str, Any]:
    cap2_caps = [620, 800, 1000, 1240, 1983, 4000]
    ds_manifest = Path("cache/crag_repeat_v2/domain_shift/manifest.json")

    stages = [
        status_from_files("00_validate", ["cache/crag_repeat_v2/validation_report.md"]),
        status_from_files(
            "01_EXT1",
            [
                "cache/crag_repeat_v2/decomp/rule_all.jsonl",
                "cache/crag_repeat_v2/decomp/noisy_drop_0.10.jsonl",
                "cache/crag_repeat_v2/decomp/noisy_drop_0.20.jsonl",
                "cache/crag_repeat_v2/decomp/noisy_drop_0.30.jsonl",
            ],
            [
                "cache/crag_repeat_v2/decomp/llm_gpt-4.1-mini.jsonl",
                "cache/crag_repeat_v2/decomp/hybrid_gpt-4.1-mini.jsonl",
            ],
        ),
        status_from_files("02_BUD", ["results/vldb_ablation/budget_calibration/summary.json"]),
        status_from_files("03_HG", ["results/vldb_ablation/hard_gate_sweep/summary.json"]),
        status_from_files(
            "04_MB",
            [
                "results/vldb_ablation/matched_baselines/BAAI_bge-base-en-v1_5_matched_offline_budget/summary.json",
                "results/vldb_ablation/matched_baselines/sentence-transformers_paraphrase-albert-small-v2_matched_offline_budget/summary.json",
            ],
        ),
        status_from_line_counts(
            "05_INJ1",
            [
                "cache/crag_repeat_v2/warmup_llm/gpt-4.1-mini/original_answers.jsonl",
                "cache/crag_repeat_v2/warmup_llm/gpt-4.1-mini/all_answers.jsonl",
                "cache/attrsc_warmup_v5_cap620_llm_original.pkl",
                "cache/attrsc_warmup_v5_cap620_llm_full.pkl",
                "cache/attrsc_warmup_v5_cap620_llm_full_asr_0.70.pkl",
                "results/vldb_ablation/inj1_full_gpt/INJ1_gold_control_no_C15/summary.json",
                "results/vldb_ablation/inj1_full_gpt/INJ1_llm_original_no_C15/summary.json",
                "results/vldb_ablation/inj1_full_gpt/INJ1_llm_full_no_C15/summary.json",
                "results/vldb_ablation/inj1_full_gpt/INJ1_llm_full_asr_0.70_no_C15/summary.json",
            ],
            {
                "cache/crag_repeat_v2/warmup_llm/gpt-4.1-mini/original_answers.jsonl": 620,
                "cache/crag_repeat_v2/warmup_llm/gpt-4.1-mini/all_answers.jsonl": 6951,
            },
        ),
        track_status(),
        cap2_status(cap2_caps),
        domain_shift_status(ds_manifest),
        status_from_files(
            "09_SCALE1",
            [
                "results/vldb_ablation/scale_lookup/scale_1000/summary.json",
                "results/vldb_ablation/scale_lookup/scale_10000/summary.json",
                "results/vldb_ablation/scale_lookup/scale_100000/summary.json",
            ],
            [
                "cache/vldb_scale_states/attrsc_synthetic_scale_100000.pkl",
                "cache/vldb_scale_states/attrsc_synthetic_scale_100000.pkl.meta.json",
            ],
        ),
    ]

    return {
        "queue_order": [
            "validate",
            "EXT1",
            "BUD",
            "HG",
            "MB",
            "INJ1",
            "Track A/B",
            "CAP2",
            "DS1",
            "SCALE1",
        ],
        "stages": stages,
        "scale_100000_build": scale_progress(Path("logs/vldb_ablation/scale_lookup/build_100000.log")),
        "api_blocked_stages": [
            "INJ1 generated-answer creation/evaluation",
            "Track B stream write-back",
            "CAP2 GPT evaluation",
            "DS1 GPT evaluation",
        ],
    }


def markdown(report: dict[str, Any]) -> str:
    lines = ["# VLDB Queue Artifact Audit", ""]
    lines.append("| Stage | Status | Missing required artifacts |")
    lines.append("|---|---|---|")
    for stage in report["stages"]:
        missing = stage.get("missing")
        if missing is None and stage["stage"] == "08_DS1":
            missing = [
                v["summary"] for v in stage.get("variants", [])
                if not v.get("summary_exists")
            ]
        missing_text = "<br>".join(missing) if missing else ""
        lines.append(f"| {stage['stage']} | {stage['status']} | {missing_text} |")
    scale = report["scale_100000_build"]
    lines.extend([
        "",
        "## SCALE1 100k Build",
        "",
        f"- Status: `{scale.get('status')}`",
        f"- Progress: `{scale.get('inserted', 'n/a')}/{scale.get('target', 'n/a')}`",
        f"- Recent rate: `{scale.get('recent_entries_per_min', 'n/a')}` entries/min",
        f"- ETA: `{format_duration(scale.get('eta_seconds'))}`",
        "",
        "## API-Gated Stages",
        "",
    ])
    for item in report["api_blocked_stages"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Audit VLDB queue artifacts")
    p.add_argument("--out-json", default="logs/vldb_ablation/queue_audit/latest.json")
    p.add_argument("--out-md", default="logs/vldb_ablation/queue_audit/latest.md")
    args = p.parse_args()

    report = build_report()
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    out_md.write_text(markdown(report))
    print(markdown(report))


if __name__ == "__main__":
    main()
