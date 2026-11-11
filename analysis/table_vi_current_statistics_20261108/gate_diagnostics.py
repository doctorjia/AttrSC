#!/usr/bin/env python3
"""Recompute descriptive gate statistics from the two existing calibration traces.

No cache lookups, model calls, experiment runs, or source-file writes occur.
Only the derived gate_counts.csv is written, unless --check-only is supplied.
The immutable fields of table_vi_audit.json are independently checked; the
script does not overwrite that audit or refresh its historical status snapshot.

cohort_type=quarter means four consecutive, approximately equal groups in
request order (请求顺序四分位), NOT calendar quarters. numpy.array_split gives
2,136 / 2,136 / 2,135 / 2,135 requests for this 8,542-request trace. The two
half cohorts each contain 4,271 chronological requests. Decision and
any_rejection cohorts are descriptive subsets, not randomized comparisons.

Counts of rejected candidates refer to (request, cached-entry) exposures.
The same entry may be counted at many requests. These counts have no
independent answer-validity labels and are not Table VI removed-invalid HITs.

Run from any directory:
    python /root/AttrSC/analysis/table_vi_current_statistics_20261108/gate_diagnostics.py
    python /root/AttrSC/analysis/table_vi_current_statistics_20261108/gate_diagnostics.py --check-only

Requires Python 3 and numpy. Source inputs are retained raw calibration
seed-142 traces, each at threshold 0.82, with one separately evolving cache.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np


TRACE_SUFFIXES = {
    "gptcache": "gptcache/0bf4fa632ca2/seed-142/trace.jsonl",
    "filtered_gptcache": "filtered_gptcache/0bf4fa632ca2/seed-142/trace.jsonl",
}


def load_trace(path: Path) -> tuple[list[dict], str]:
    """Retain just the needed fields and hash the original trace bytes."""
    records = []
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            event = json.loads(raw)
            candidate = event["audit"].get("candidate")
            event["audit"]["candidate"] = (
                {"origin_query_id": candidate["origin_query_id"]}
                if candidate is not None else None
            )
            records.append({key: event[key] for key in (
                "position", "query_id", "kind", "baseline_tokens",
                "answer_sha256", "audit", "report",
            )})
    return records, digest.hexdigest()


def statistics(rows: list[dict], cohort_type: str, cohort: str) -> dict:
    rejected = np.array([row["audit"]["rejected_entries"] for row in rows])
    total = np.array([row["audit"]["total_entries"] for row in rows])
    nonempty = total > 0
    reasons = collections.Counter(row["audit"]["reason"] for row in rows)
    return {
        "cohort_type": cohort_type,
        "cohort": cohort,
        "start_trace_line": min(row["position"] for row in rows) + 1,
        "end_trace_line": max(row["position"] for row in rows) + 1,
        "events": len(rows),
        "HIT": sum(row["kind"] == "hit" for row in rows),
        "MISS": sum(row["kind"] == "miss" for row in rows),
        "baseline_tokens_B": sum(row["baseline_tokens"] for row in rows),
        "gross_reused_tokens": sum(row["baseline_tokens"] for row in rows if row["kind"] == "hit"),
        "empty_events": reasons["empty"],
        "below_threshold_events": reasons["below_threshold"],
        "accepted_events": reasons["accepted"],
        "gate_reject_all_candidates_events": reasons["gate_reject"],
        "candidate_pair_exposures": int(total.sum()),
        "rejected_candidate_pair_exposures": int(rejected.sum()),
        "survivor_candidate_pair_exposures": int((total - rejected).sum()),
        "candidate_pair_rejection_fraction": float(rejected.sum() / total.sum()) if total.sum() else None,
        "events_with_any_rejection": int((rejected > 0).sum()),
        "event_any_rejection_fraction": float((rejected > 0).mean()),
        "events_without_rejection": int((rejected == 0).sum()),
        "nonempty_cache_events": int(nonempty.sum()),
        "event_mean_rejection_fraction_nonempty": float(np.mean(rejected[nonempty] / total[nonempty])) if nonempty.any() else None,
        "rejected_candidate_count_mean": float(rejected.mean()),
        "rejected_candidate_count_p50": float(np.quantile(rejected, .5)),
        "rejected_candidate_count_p95": float(np.quantile(rejected, .95)),
        "rejected_candidate_count_max": int(rejected.max()),
        "baseline_tokens_at_events_with_any_rejection": sum(row["baseline_tokens"] for row in rows if row["audit"]["rejected_entries"] > 0),
        # The trace never records per-attribute rejection reasons.
        "attribute_specific_rejection_counts": None,
    }


def build_cohorts(filtered: list[dict]) -> list[dict]:
    cohorts = [statistics(filtered, "overall", "all")]
    for parts, name in ((2, "half"), (4, "quarter")):
        for number, indices in enumerate(np.array_split(np.arange(len(filtered)), parts), 1):
            cohorts.append(statistics([filtered[int(index)] for index in indices], name, str(number)))
    for kind in ("hit", "miss"):
        cohorts.append(statistics([row for row in filtered if row["kind"] == kind], "decision", kind))
    for any_rejection in (False, True):
        rows = [row for row in filtered if (row["audit"]["rejected_entries"] > 0) == any_rejection]
        cohorts.append(statistics(rows, "any_rejection", str(any_rejection).lower()))
    return cohorts


def first_divergence(gpt: list[dict], filtered: list[dict]) -> dict:
    original, variant = next((a, b) for a, b in zip(gpt, filtered) if a["kind"] != b["kind"])
    position = original["position"]
    return {
        "trace_line": position + 1,
        "position_zero_based": position,
        "query_id": original["query_id"],
        "gpt_kind": original["kind"],
        "filtered_kind": variant["kind"],
        "gpt_score": original["audit"]["score"],
        "filtered_score": variant["audit"]["score"],
        "gpt_candidate_origin": original["audit"]["candidate"]["origin_query_id"] if original["audit"]["candidate"] else None,
        "filtered_candidate_origin": variant["audit"]["candidate"]["origin_query_id"] if variant["audit"]["candidate"] else None,
        "filtered_pre_decision_entries": variant["audit"]["total_entries"],
        "filtered_rejected_entries": variant["audit"]["rejected_entries"],
        "filtered_survivors": variant["audit"]["tier1_candidates"],
        "gpt_baseline_tokens": original["baseline_tokens"],
        "gpt_prior_admission_count": sum(row["report"]["admissions"] for row in gpt[:position]),
        "filtered_prior_admission_count": sum(row["report"]["admissions"] for row in filtered[:position]),
    }


def main() -> None:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=directory.parents[1])
    parser.add_argument("--output", type=Path, default=directory / "gate_counts.csv")
    parser.add_argument("--audit", type=Path, default=directory / "table_vi_audit.json")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    calibration = args.repo / "results/attrsc_lmarena_paper_ai_audit_v2/calibration"
    loaded = {method: load_trace(calibration / suffix) for method, suffix in TRACE_SUFFIXES.items()}
    traces = {method: item[0] for method, item in loaded.items()}
    gpt, filtered = traces["gptcache"], traces["filtered_gptcache"]
    if len(gpt) != len(filtered) or not all(
        a["query_id"] == b["query_id"] and a["baseline_tokens"] == b["baseline_tokens"]
        and a["position"] == b["position"] == index
        for index, (a, b) in enumerate(zip(gpt, filtered))
    ):
        raise ValueError("Traces do not share the same complete request order and token baseline")
    for row in filtered:
        audit = row["audit"]
        if audit["total_entries"] != audit["rejected_entries"] + audit["tier1_candidates"]:
            raise ValueError(f"Candidate counts do not reconcile at position {row['position']}")
    cohorts = build_cohorts(filtered)
    additive = (
        "events", "HIT", "MISS", "baseline_tokens_B", "candidate_pair_exposures",
        "rejected_candidate_pair_exposures", "survivor_candidate_pair_exposures", "events_with_any_rejection",
    )
    for cohort_type in ("half", "quarter", "decision", "any_rejection"):
        for key in additive:
            if sum(row[key] for row in cohorts if row["cohort_type"] == cohort_type) != cohorts[0][key]:
                raise ValueError(f"Cohort reconciliation failed: {cohort_type}/{key}")
    audit_document = json.loads(args.audit.read_text())
    if cohorts != audit_document["candidate_gate_diagnostics"]:
        raise ValueError("Recomputed cohort values differ from table_vi_audit.json")
    comparison = audit_document["between_independent_trajectory_comparison"]
    checks = {
        "first_different_hit_miss_decision": first_divergence(gpt, filtered),
        "final_entries": {method: rows[-1]["report"]["memory"]["entries"] for method, rows in traces.items()},
        "same_served_answer_count": sum(a["answer_sha256"] == b["answer_sha256"] for a, b in zip(gpt, filtered)),
        "different_served_answer_count": sum(a["answer_sha256"] != b["answer_sha256"] for a, b in zip(gpt, filtered)),
        "both_hit_same_answer": sum(a["kind"] == b["kind"] == "hit" and a["answer_sha256"] == b["answer_sha256"] for a, b in zip(gpt, filtered)),
        "both_hit_different_answer": sum(a["kind"] == b["kind"] == "hit" and a["answer_sha256"] != b["answer_sha256"] for a, b in zip(gpt, filtered)),
    }
    for key, value in checks.items():
        if value != comparison[key]:
            raise ValueError(f"Paired trace calculation differs from audit: {key}")
    for method, suffix in TRACE_SUFFIXES.items():
        provenance = next(row for row in audit_document["provenance"] if row["path"].endswith(suffix))
        if loaded[method][1] != provenance["sha256"]:
            raise ValueError(f"Source SHA256 differs from audit: {method}")
    if audit_document["availability"]["calibration_B"] != cohorts[0]["baseline_tokens_B"]:
        raise ValueError("Baseline B differs from audit")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(cohorts[0]))
    writer.writeheader()
    writer.writerows(cohorts)
    csv_bytes = buffer.getvalue().encode("utf-8")
    if args.check_only:
        if args.output.read_bytes() != csv_bytes:
            raise ValueError("Existing gate_counts.csv differs from recomputed CSV")
    else:
        args.output.write_bytes(csv_bytes)
    print(json.dumps({
        "status": "VERIFIED",
        "mode": "check_only" if args.check_only else "recomputed_csv",
        "rows": len(cohorts), "events": len(filtered),
        "baseline_tokens_B": cohorts[0]["baseline_tokens_B"],
        "rejected_candidate_pair_exposures": cohorts[0]["rejected_candidate_pair_exposures"],
        "csv_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "source_sha256_verified": True,
        "audit_values_verified": True,
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
