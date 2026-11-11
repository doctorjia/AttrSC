"""Regression checks for the numerics/cold-checkpoint repair, without live services."""

import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from benchmarks.lmarena_stream.embedding import StableOllamaEmbedding, EmbeddingUsage
from benchmarks.lmarena_stream.campaign import write_report


class Client:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.bodies = []

    def post(self, url, *, json):
        self.bodies.append(json)
        code, body = next(self.responses)
        return httpx.Response(code, json=body, request=httpx.Request("POST", url))

    def close(self):
        pass


def valid():
    return {"embeddings": [[1.] + [0.] * 4095], "prompt_eval_count": 3, "total_duration": 12}


def test_numerical_retry_preserves_failed_call_and_fixed_model_options(tmp_path):
    client = Client([(500, {"error": "unsupported value: NaN"}), (200, valid())])
    usage = EmbeddingUsage(tmp_path / "usage.jsonl", 0)
    backend = StableOllamaEmbedding("http://local/v1", lock_path=tmp_path / "lock", client=client,
                                   observer=usage.observer("policy"))
    np.testing.assert_array_equal(backend.encode("already acquired prompt"), valid()["embeddings"][0])
    assert [b["options"]["num_batch"] for b in client.bodies] == [32, 16]
    assert all(b["options"]["num_ctx"] == 32768 and b["truncate"] for b in client.bodies)
    totals = usage.totals()["policy"]
    assert totals["calls"] == 2 and totals["failed_calls"] == 1 and totals["observed_input_tokens"] == 3
    assert totals["unknown_input_token_calls"] == 1
    usage.close()
    # Opening after restart retains physical calls, including the failed attempt.
    again = EmbeddingUsage(tmp_path / "usage.jsonl", 0)
    assert again.totals() == {"policy": totals}
    again.close()


@pytest.mark.parametrize("body", [{"embeddings": [[float("nan")] * 4096]},
                                   {"embeddings": [[0.] * 4096]}, {"embeddings": [[1.]]}])
def test_invalid_embeddings_are_never_replaced_with_a_cacheable_vector(tmp_path, body):
    client = Client([(200, body), (200, body)])
    backend = StableOllamaEmbedding("http://local/v1", lock_path=tmp_path / "lock", client=client)
    # httpx's strict JSON constructor refuses NaN: create this response through raw bytes instead.
    if not np.isfinite(body["embeddings"]).all():
        def post(url, *, json):
            return httpx.Response(200, content=b'{"embeddings":[[NaN]]}', request=httpx.Request("POST", url))
        client.post = post
    with pytest.raises(ValueError):
        backend.encode("current prompt")


def test_report_shows_terminal_failures_pause_and_live_retry_over_stale_result(tmp_path):
    jobs = [{"id": f"fixture/{config}/seed_{seed}", "method": "fixture", "config_id": config,
             "reference": config == "default", "seed": seed, "parameters": {"x": config}, "binding": {}}
            for config in ["default", "tuned"] for seed in [42, 43, 44]]
    manifest = {"jobs": jobs, "methods": ["fixture"], "seeds": [42, 43, 44],
                "query_count": 42580, "protocol_sha256": "fixture"}
    for job in jobs[:3]:
        d = tmp_path / "runs" / job["id"]
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({"status": "failed", "cause": "embedding NaN", "summary": {"requests": 5}}))
    (tmp_path / "control.json").write_text(json.dumps({"tuning_paused": True}))
    report = write_report(tmp_path, manifest)
    assert report["methods"]["fixture"]["default"]["state_counts"] == {"failed": 3}
    assert "失败 3" in (tmp_path / "report.md").read_text()
    assert report["execution_counts"] == {"failed": 3, "paused": 3}
    (tmp_path / "queue.json").write_text(json.dumps({"jobs": {jobs[0]["id"]: {"status": "running", "attempts": 3}}}))
    report = write_report(tmp_path, manifest)
    seed = report["methods"]["fixture"]["default"]["seeds"]["42"]
    assert seed["status"] == "running" and seed["last_error"] == "embedding NaN"
    assert report["rankable_completed_runs"] == 0


def test_explicit_repair_and_defaults_retry_preserve_bindings_results_and_attempt_counts(tmp_path, monkeypatch):
    import importlib.util
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("stream_campaign_repair_cli", Path(__file__).parents[1] / "scripts/run_attrsc_lmarena_streaming.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "implementation_hash", lambda: "repaired")
    monkeypatch.setattr(cli, "write_report", lambda *_: None)
    jobs = [{"id": "default", "reference": True, "binding": {"implementation_sha256": "original"}},
            {"id": "tuned", "reference": False, "binding": {"implementation_sha256": "original"}}]
    manifest = {"implementation_sha256": "original", "jobs": jobs, "max_attempts": 2}
    queue = {"jobs": {"default": {"status": "failed", "attempts": 2},
                      "tuned": {"status": "failed", "attempts": 2}}}
    (tmp_path / "campaign.json").write_text(json.dumps(manifest))
    (tmp_path / "queue.json").write_text(json.dumps(queue))
    result = tmp_path / "runs/default/result.json"
    result.parent.mkdir(parents=True)
    result.write_text('{"physical_costs":{"training":{"seconds":123}}}')
    original_bytes = result.read_bytes()
    cli.manage_campaign(SimpleNamespace(directory=tmp_path, command="activate-repair", reason="Verified numerical/memo repair"))
    revised = json.loads((tmp_path / "campaign.json").read_text())
    assert revised["jobs"] == jobs and revised["implementation_sha256"] == "original"
    assert revised["active_implementation_sha256"] == "repaired"
    cli.manage_campaign(SimpleNamespace(directory=tmp_path, command="resume-defaults"))
    queue = json.loads((tmp_path / "queue.json").read_text())
    assert queue["jobs"]["default"] == {"status": "pending", "attempts": 2, "retry_limit": 4}
    assert queue["jobs"]["tuned"]["status"] == "failed"
    assert json.loads((tmp_path / "control.json").read_text())["tuning_paused"]
    assert result.read_bytes() == original_bytes
