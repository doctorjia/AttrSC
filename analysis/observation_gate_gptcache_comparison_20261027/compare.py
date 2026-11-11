#!/usr/bin/env python3
"""Read-only reconciliation of Stage B probabilities and completed GPTCache seed 42.

This compares descriptive scales, not controlled policy performance: populations,
encoders, scoring implementations and cache histories differ. No new model calls.
"""
from pathlib import Path
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
B = ROOT / "analysis/observation_gate_stage_b_20261026"
G = ROOT / "results/attrsc_lmarena_streaming_v2/p5_formal/runs/gptcache/6bd991da3939/seed_42"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def rates(method, scope, n, hits, correct, wrong, mode):
    assert np.isclose(hits, correct + wrong)
    return dict(method=method, scope=scope, mode=mode, requests=n,
                hits=hits, correct_hits=correct, wrong_hits=wrong,
                hit_rate=hits/n, correct_hits_per_request=correct/n,
                wrong_hits_per_request=wrong/n, hit_precision=correct/hits,
                wrong_share_of_hits=wrong/hits)


def main():
    inputs = [B / "event_probabilities.parquet", B / "pooled_metrics.csv",
              G / "events.jsonl", G / "result.json"]
    before = {str(p): sha(p) for p in inputs}
    result = json.loads((G / "result.json").read_text())
    assert result["status"] == "complete"
    counts = Counter()
    ids, positions = set(), set()
    for line in (G / "events.jsonl").open():
        r = json.loads(line)
        assert r["query_id"] not in ids and r["position"] not in positions
        ids.add(r["query_id"])
        positions.add(r["position"])
        counts["requests"] += 1
        if r["kind"] == "hit":
            counts["hits"] += 1
            counts["correct_hits" if r["score"]["equivalent"] else "wrong_hits"] += 1
        else:
            assert r["kind"] == "miss"
            counts["misses"] += 1
    assert positions == set(range(counts["requests"]))
    assert all(counts[k] == result["summary"][k] for k in counts)
    rows = [rates("gptcache", "seed42", counts["requests"], counts["hits"],
                  counts["correct_hits"], counts["wrong_hits"], "observed_streaming_v2")]
    events = pd.read_parquet(B / "event_probabilities.parquet")
    pooled = pd.read_csv(B / "pooled_metrics.csv")
    diagnostics = []
    for method, group in events.groupby("series"):
        for scope, frame in [("all_3_seeds", group), ("seed42", group[group.seed == 42])]:
            p, y = frame.p_m0, frame.candidate_correct
            assert np.isfinite(p).all() and p.between(0, 1).all()
            rows.append(rates(method, scope, len(frame), float(p.sum()),
                              float(p[y].sum()), float(p[~y].sum()), "fixed_history_expected_m0"))
            diagnostics.append(dict(method=method, scope=scope,
                share_probability_at_most_005=float((p <= .05).mean()),
                median_probability=float(p.median()),
                no_candidate=int((~frame.has_candidate).sum()),
                failed_fits=int((frame.has_candidate & ~frame.fit_valid).sum()),
                selected_candidate_correct_fraction=float(y.mean()),
                share_selected_correct_candidates_reused=float(p[y].sum()/y.sum())))
        reference = pooled[(pooled.series == method) & (pooled.real_observation_gate == 0)].iloc[0]
        assert np.isclose(group.p_m0.sum(), reference.expected_hits, rtol=0, atol=1e-8)
    assert before == {str(p): sha(p) for p in inputs}
    pd.DataFrame(rows).to_csv(OUT / "comparison.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(OUT / "remaining_probability_gate.csv", index=False)
    receipt = dict(created_at=datetime.now(ZoneInfo("Asia/Hong_Kong")).isoformat(),
        input_sha256=before, script_sha256=sha(Path(__file__)),
        gptcache_counts_recomputed_from_all_events=dict(counts),
        validations_passed=True, sources_unchanged=True,
        limitations=["Different populations and policies: descriptive comparison only.",
            "Stage B fixes original candidates, scores, admissions and prior MISS feedback.",
            "m=0 removes only count prerequisite; native logistic/probability rule remains.",
            "Low-count variance extension uses v(6); no original statistical guarantee.",
            "GPTCache uses original live HIT labels, not later offline rescoring.",
            "All correctness metrics use answer-equivalence proxies, not human assessment."])
    (OUT / "validation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(diagnostics).to_string(index=False))


if __name__ == "__main__":
    main()
