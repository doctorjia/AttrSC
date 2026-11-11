"""Transactional restart, seven-method grid and honest partial-result selection."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.lmarena_stream.adapters import METHODS
from benchmarks.lmarena_stream.campaign import expand_trials, summarize
from benchmarks.lmarena_stream.checkpoint import CheckpointStore
from benchmarks.lmarena_stream.durable import DurableLog, reconcile_billing
from benchmarks.lmarena_stream.engine import OnlineEngine, PrivateExample, EvaluationFailure
from benchmarks.lmarena_stream.policy_state import export_policy, restore_policy
from benchmarks.lmarena_stream.scoring import CosineAnswerScorer, GenerationEstimator
from tests.test_lmarena_stream_adapters import Encoder, policy, PROTOCOL


def engine(records, **kwargs):
    return OnlineEngine(records, scorer=CosineAnswerScorer(Encoder().encode, dimensions=2, model="fixture"),
                        estimator=GenerationEstimator(lambda _: 2, lambda _: 3, model="fixture", tokenizer="fixture"),
                        expected_requests=len(records), collect_events=True, checkpoint_every=4, **kwargs)


@pytest.mark.parametrize("method", METHODS)
def test_checkpoint_resume_matches_uninterrupted_decisions_and_accounting(method, tmp_path):
    records = [PrivateExample(i, f"question {i}", "alpha" if i < 8 else "beta") for i in range(14)]
    full_policy = policy(method)
    full = engine(records).run(lambda: full_policy, seed=42)
    partial_policy = policy(method)
    store = CheckpointStore(tmp_path / "checkpoint", {"method": method}, reserve_bytes=0)
    def checkpoint(p, state):
        store.save({"engine": state, "policy": export_policy(p), "event_bytes": 0})
    prefix = engine(records).run(lambda: partial_policy, seed=42, checkpoint=checkpoint,
                                 stop_requested=lambda: partial_policy._position == 6)
    assert prefix.summary["status"] == "interrupted" and prefix.summary["requests"] == 6
    saved = store.load()
    recovered = policy(method)
    suffix = engine(records).run(lambda: recovered, seed=42, resume_state=saved["engine"],
                                 restore_policy=lambda p: restore_policy(p, saved["policy"]), checkpoint=checkpoint)
    assert suffix.summary["status"] == "complete"
    def decisions(events):
        return [(e.position, e.query_id, e.kind, e.score, e.answer_sha256, e.candidate_entry_id,
                 e.feedback_reason, e.real_observations, e.report.admissions) for e in events]
    assert decisions(prefix.events + suffix.events) == decisions(full.events)
    for key in ("requests", "hits", "misses", "wrong_hits", "wrong_answers", "entry_admissions", "real_observations",
                "synthetic_anchors", "training_steps", "actual_extra_llm_tokens", "net_correct_hit_token_savings"):
        assert suffix.summary[key] == full.summary[key], key
    assert recovered._position == 14
    assert suffix.summary["phase_seconds"]["recovery"] > 0
    assert len(list((tmp_path / "checkpoint").glob("generation-*"))) == 2


def test_checkpoint_rejects_wrong_binding_corruption_and_inflight_state(tmp_path):
    store = CheckpointStore(tmp_path, {"seed": 42}, reserve_bytes=0)
    state = {"engine": {"cursor": 0}, "x": np.array([1., 2.]), "tuple": (1, 2)}
    store.save(state)
    assert store.load()["tuple"] == (1, 2)
    with pytest.raises(ValueError, match="another protocol"):
        CheckpointStore(tmp_path, {"seed": 43}, reserve_bytes=0).load()
    generation = json.loads((tmp_path / "current.json").read_text())["generation"]
    (tmp_path / generation / "arrays.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="corrupt"):
        store.load()
    adapter = policy("gptcache")
    adapter.initialize(42)
    from benchmarks.lmarena_stream.contracts import CurrentQuery
    adapter.decide(CurrentQuery(0, 0, "current"))
    with pytest.raises(RuntimeError, match="fully committed"):
        export_policy(adapter)


def test_failed_checkpoint_does_not_replace_committed_pointer(tmp_path):
    store = CheckpointStore(tmp_path, {}, reserve_bytes=0, max_bytes=1024)
    store.save({"engine": {"cursor": 1}})
    pointer = (tmp_path / "current.json").read_bytes()
    with pytest.raises(OSError):
        store.save({"engine": {"cursor": 2}, "large": np.zeros(1000)})
    assert (tmp_path / "current.json").read_bytes() == pointer
    assert store.load()["engine"]["cursor"] == 1
    assert not list(tmp_path.glob(".stage-*"))


def test_torn_event_tail_is_not_double_counted_and_costs_survive(tmp_path):
    path = tmp_path / "events.jsonl"
    log = DurableLog(path, reserve=0)
    log.write({"position": 0, "costs": []})
    boundary = log.offset
    log.write({"position": 1, "costs": [{"category": "training", "seconds": 3., "optimizer_steps": 2}]})
    log.close()
    with path.open("ab") as handle:
        handle.write(b'{"position":2')
    resumed = DurableLog(path, committed_bytes=boundary, reserve=0)
    assert resumed.offset == boundary
    assert resumed.tail_costs["training"]["optimizer_steps"] == 2
    resumed.close()


def test_frozen_grid_is_252_unique_jobs_with_defaults_reused():
    jobs = expand_trials(PROTOCOL)
    assert len(jobs) == len({j["id"] for j in jobs}) == 252
    assert sum(job["reference"] for job in jobs) == 21
    assert all(j["reference"] for j in jobs[:21])
    for method in PROTOCOL["methods"]:
        selected = [j for j in jobs if j["method"] == method]
        assert len({j["config_id"] for j in selected}) == 12
        assert {j["seed"] for j in selected} == {42, 43, 44}


def selection_fixture():
    jobs = [{"id": f"{threshold}-{seed}", "method": "fixture", "config_id": str(threshold),
             "parameters": {"threshold": threshold}, "reference": threshold == .85, "seed": seed, "binding": {}}
            for threshold in (.8, .85) for seed in (42, 43, 44)]
    manifest = {"jobs": jobs, "methods": ["fixture"], "seeds": [42, 43, 44], "query_count": 10, "protocol_sha256": "fixture"}
    results = {j["id"]: {"status": "complete", "binding": {}, "accounting_complete": True,
                         "summary": {"status": "complete", "requests": 10, "hits": 0, "wrong_hits": 0,
                                     "net_correct_hit_token_savings": 0, "gpu_seconds": 1., "costs": {}}} for j in jobs}
    return manifest, results


def test_selection_waits_for_all_three_seeds_and_all_configs():
    manifest, results = selection_fixture()
    one = results.pop("0.8-44")
    report = summarize(manifest, results)["methods"]["fixture"]
    assert report["default"]["complete"]
    assert report["selected"] is None and report["hindsight_status"] == "pending_complete_grid"
    results["0.8-44"] = one
    report = summarize(manifest, results)["methods"]["fixture"]
    assert report["selected_config_id"] == "0.85"  # '5' sorts before the closing brace in canonical JSON.
    assert report["selected"]["reported_wrong_hit_rates"] == [None, None, None]
    assert report["hindsight_label"] == "best_in_hindsight_not_unbiased_test"
    results["0.8-44"]["accounting_complete"] = False
    assert summarize(manifest, results)["methods"]["fixture"]["selected"] is None


def test_selection_uses_mean_seed_error_not_pooled_error_and_reports_infeasible():
    manifest, results = selection_fixture()
    for record in results.values():
        record["summary"].update(hits=100, wrong_hits=1, net_correct_hit_token_savings=10)
    results["0.8-42"]["summary"].update(hits=1, wrong_hits=1, net_correct_hit_token_savings=10000)
    selected = summarize(manifest, results)["methods"]["fixture"]
    assert selected["selected_config_id"] == "0.85"
    for record in results.values():
        record["summary"].update(hits=10, wrong_hits=1)
    assert summarize(manifest, results)["methods"]["fixture"]["hindsight_status"] == "infeasible"


def test_billing_reconciliation_includes_failed_calls_without_duplicate_token_credit():
    from collections import Counter
    summary = {"requests": 10, "costs": {"judge": {"input_tokens": 10, "output_tokens": 2, "calls": 1}},
               "actual_extra_llm_tokens": 12, "net_correct_hit_token_savings": 88}
    receipts = {"judge": Counter(input_tokens=30, output_tokens=6, calls=3, seconds=5.)}
    reconcile_billing(summary, receipts)
    assert summary["actual_extra_llm_tokens"] == 36 and summary["net_correct_hit_token_savings"] == 64
    reconcile_billing(summary, receipts)
    assert summary["actual_extra_llm_tokens"] == 36


def test_large_gate_refit_logs_preserve_totals_with_bounded_event_size(tmp_path):
    from benchmarks.lmarena_stream.contracts import Cost, UpdateReport
    from benchmarks.lmarena_stream.engine import Event
    from benchmarks.lmarena_stream.scoring import Score, TokenEstimate
    from benchmarks.lmarena_stream.formal import curves
    costs = (Cost("training", calls=1, seconds=.01, optimizer_steps=2),) * 10000
    event = Event(0, 0, "miss", Score(True, 1.), "prompt-hash", "answer-hash", None,
                  TokenEstimate(2, 3), "miss", 0, costs,
                  UpdateReport(costs=costs, training_stop_reasons=("fit_complete",) * 10000), 0., 1., 0., 0.)
    log = DurableLog(tmp_path / "events.jsonl", reserve=0)
    log(event)
    log.close()
    assert log.path.stat().st_size < 2500
    row = json.loads(log.path.read_text())
    assert row["costs"][0]["optimizer_steps"] == 20000
    assert row["report"]["training_stop_reason_counts"] == {"fit_complete": 10000}
    assert curves(log.path)[0]["cumulative"]["training_seconds"] == pytest.approx(100.)
