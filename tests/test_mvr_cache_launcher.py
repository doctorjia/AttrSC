from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import pytest

from scripts import eval_mvr_cache as launcher


def test_launch_uses_local_source_and_preserves_relative_paths(tmp_path, monkeypatch):
    """Exercise actual child-process dispatch without ML dependencies or weights."""
    checkout = tmp_path / "upstream"
    benchmarks = checkout / "mvr-cache/benchmarks"
    benchmarks.mkdir(parents=True)
    (benchmarks / "__init__.py").touch()
    (benchmarks / "eval_sembenchmark_verified_splitter.py").write_text(
        "import json, os, sys\n"
        "print(json.dumps({'argv': sys.argv[1:], 'cwd': os.getcwd(), 'source': __file__}))\n",
        encoding="utf-8",
    )
    revision = "pinned-test-revision"
    # HEAD validation is independent of subprocess dispatch; no test Git commit needed.
    monkeypatch.setattr(launcher.subprocess, "check_output", lambda *a, **k: revision)
    monkeypatch.setattr(launcher, "REPO_ROOT", tmp_path)
    manifest = {"checkout": "upstream", "revision": revision,
                "evaluation_module": "benchmarks.eval_sembenchmark_verified_splitter"}
    checkpoint = tmp_path / "splitter.ckpt"
    checkpoint.touch()
    args = argparse.Namespace(dataset="relative/data.parquet", splitter_checkpoint=str(checkpoint), dry_run=False)
    extra = ["--candidate-k", "5", "--output-json", "relative/results.json"]
    command, env = launcher.build_command(args, extra, manifest)
    result = subprocess.run(command, env=env, cwd=tmp_path, check=True, capture_output=True, text=True)
    payload = json.loads(result.stdout)
    assert payload["cwd"] == str(tmp_path)
    assert Path(payload["source"]).is_relative_to(checkout)
    assert payload["argv"][:2] == ["--dataset", "relative/data.parquet"]
    assert payload["argv"][-4:] == extra
    assert "multivector_top_k" in payload["argv"]


def test_existing_checkout_is_never_overwritten(tmp_path):
    marker = tmp_path / "local-change.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="leaving it untouched"):
        launcher.fetch_checkout(tmp_path, {"repository": "unused", "revision": "unused"})
    assert marker.read_text() == "keep"


def test_missing_source_has_actionable_error(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "REPO_ROOT", tmp_path)
    with pytest.raises(ValueError, match="--fetch"):
        launcher.build_command(argparse.Namespace(), [], {"checkout": "absent"})


@pytest.mark.parametrize("dataset_name", ["AnswerReuse-Arena", "attrsc_LMArena"])
def test_attrsc_target_never_uses_id_set_equality_evaluator(tmp_path, monkeypatch, dataset_name):
    source = tmp_path / "upstream/mvr-cache/benchmarks"
    source.mkdir(parents=True)
    (source / "eval_sembenchmark_verified_splitter.py").touch()
    monkeypatch.setattr(launcher, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(launcher.subprocess, "check_output", lambda *a, **k: "pin")
    args = argparse.Namespace(dataset=str(tmp_path / "data" / dataset_name / "train.parquet"),
                              splitter_checkpoint="not-present.ckpt", dry_run=True)
    command, _ = launcher.build_command(args, ["--max-samples", "32", "--splitter-device", "cpu"],
        {"checkout": "upstream", "revision": "pin", "evaluation_module": "upstream.evaluator"})
    assert command[1] == str(tmp_path / "scripts/eval_mvr_cache_attrsc_lmarena.py")
    assert "--dataset" not in command
    assert command[-4:] == ["--max-events", "32", "--device", "cpu"]
