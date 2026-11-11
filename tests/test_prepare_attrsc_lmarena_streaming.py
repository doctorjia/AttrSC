"""P1 integrity, population coverage, reproducibility and disk-budget contracts."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from benchmarks.lmarena_stream import data
from benchmarks.lmarena_stream.protocol import METHODS, configurations, load_protocol, validate_protocol


ROOT = Path(__file__).resolve().parents[1]


def _refresh_source_manifest(source: Path) -> None:
    manifest = json.loads((source / "dataset_manifest.json").read_text())
    manifest["outputs"] = {
        key: {"path": str(source / name), **data.file_record(source / name)}
        for key, name in data.SOURCE_FILES.items() if key != "manifest"
    }
    data.write_json(source / "dataset_manifest.json", manifest)


@pytest.fixture
def sample(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    # Source rows need not be ordered by query ID: the inventory must preserve their positions.
    row_ids = [2, 0, 5, 1, 4, 3]
    degree = [1, 2, 1, 0, 0, 0]
    pq.write_table(pa.table({
        "id": row_ids, "prompt": [f"query {i}" for i in row_ids],
        "response_gpt-4.1-nano": [f"canonical answer {i}" for i in row_ids],
        "source_row_id": [100 + i for i in row_ids],
        "semantic_neighbor_count": [degree[i] for i in row_ids],
    }), source / "train.parquet")
    pq.write_table(pa.table({
        "pair_id": [0, 1], "query_id_1": [0, 1], "query_id_2": [1, 2],
        "source_row_id_1": [100, 101], "source_row_id_2": [101, 102],
        "query_sim": [0.9, 0.85], "answer_sim": [0.9, 0.4], "is_equivalent": [True, False],
    }), source / "semantic_pairs.parquet")
    data.write_json(source / "dataset_manifest.json", {
        "unique_query_count": 6, "unique_semantic_pair_count": 2,
        "equivalent_pair_count": 1, "non_equivalent_pair_count": 1,
        "duplicate_only_unique_query_count": 3,
    })
    _refresh_source_manifest(source)
    protocol = load_protocol(ROOT / "configs/attrsc_lmarena_streaming_v2.json")
    protocol["dataset"]["expected"] = {
        "queries": 6, "pairs": 2, "positive_pairs": 1, "negative_pairs": 1, "isolated_queries": 3,
    }
    config = tmp_path / "protocol.json"
    data.write_json(config, protocol)
    return source, config, tmp_path / "output"


def test_full_population_and_shared_orders(sample):
    source, config, output = sample
    source_before = {name: data.file_record(source / name) for name in data.SOURCE_FILES.values()}
    result = data.prepare_bundle(source, config, output)
    verified = data.verify_bundle(output)
    assert result["verified"] and verified["verified"]
    assert verified["counts"]["isolated_queries"] == 3
    inventory = pq.read_table(output / "query_inventory.parquet")
    assert inventory.column_names == data.INVENTORY_COLUMNS
    assert inventory["query_id"].to_pylist() == list(range(6))
    assert inventory["source_row_index"].to_pylist() == [1, 3, 0, 5, 4, 2]
    manifest = json.loads((output / "manifest.json").read_text())
    for method in METHODS:
        for seed in (42, 43, 44):
            order = np.load(output / manifest["method_orders"][method][str(seed)], allow_pickle=False)
            np.testing.assert_array_equal(order, np.random.Generator(np.random.PCG64(seed)).permutation(6))
    assert all((source / name).exists() for name in data.SOURCE_FILES.values())
    assert not (output / "train.parquet").exists()
    assert source_before == {name: data.file_record(source / name) for name in data.SOURCE_FILES.values()}
    assert verified["bundle_bytes"] < 100_000
    assert not list(output.parent.glob(".output.p1-*"))
    renamed = source.with_name("AnswerReuse-Arena")
    source.rename(renamed)
    source.symlink_to(renamed.name, target_is_directory=True)
    assert data.verify_bundle(output)["verified"]


def test_two_fresh_bundles_are_reproducible(sample):
    source, config, output = sample
    other = output.with_name("other")
    data.prepare_bundle(source, config, output)
    data.prepare_bundle(source, config, other)
    first = json.loads((output / "manifest.json").read_text())
    second = json.loads((other / "manifest.json").read_text())
    assert first["artifacts"] == second["artifacts"]
    assert first["method_orders"] == second["method_orders"]


@pytest.mark.parametrize("rehash", [False, True])
def test_corrupt_or_rehashed_order_is_rejected(sample, rehash):
    source, config, output = sample
    data.prepare_bundle(source, config, output)
    path = output / "order_seed_42.npy"
    order = np.load(path, allow_pickle=False)
    order[[0, 1]] = order[[1, 0]]
    np.save(path, order, allow_pickle=False)
    if rehash:
        manifest = json.loads((output / "manifest.json").read_text())
        manifest["artifacts"][path.name] = data.file_record(path)
        data.write_json(output / "manifest.json", manifest)
    with pytest.raises(ValueError, match="seed/algorithm|artifact hash"):
        data.verify_bundle(output)


def test_method_specific_order_is_rejected(sample):
    source, config, output = sample
    data.prepare_bundle(source, config, output)
    manifest = json.loads((output / "manifest.json").read_text())
    manifest["method_orders"]["vcache"]["42"] = "order_seed_43.npy"
    data.write_json(output / "manifest.json", manifest)
    with pytest.raises(ValueError, match="share identical orders"):
        data.verify_bundle(output)


def test_source_hash_change_is_rejected(sample):
    source, config, output = sample
    data.prepare_bundle(source, config, output)
    with (source / "train.parquet").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="source queries bytes"):
        data.verify_bundle(output)


@pytest.mark.parametrize(("filename", "column", "replacement", "message"), [
    ("train.parquet", "id", [2, 0, 5, 1, 4, 4], "query IDs"),
    ("train.parquet", "prompt", ["same"] * 6, "duplicate exact prompts"),
    ("train.parquet", "response_gpt-4.1-nano", [" "] * 6, "empty/null text"),
    ("train.parquet", "semantic_neighbor_count", [0] * 6, "neighbor counts"),
    ("semantic_pairs.parquet", "is_equivalent", [False, False], "equivalence label"),
    ("semantic_pairs.parquet", "query_id_2", [0, 2], "pair endpoints"),
    ("semantic_pairs.parquet", "source_row_id_1", [101, 101], "source row ID mapping"),
])
def test_malformed_source_rejected_before_output(sample, filename, column, replacement, message):
    source, config, output = sample
    path = source / filename
    table = pq.read_table(path)
    table = table.set_column(table.schema.get_field_index(column), column, pa.array(replacement))
    pq.write_table(table, path)
    _refresh_source_manifest(source)
    with pytest.raises(ValueError, match=message):
        data.prepare_bundle(source, config, output)
    assert not output.exists()


def test_endpoint_subset_cannot_replace_full_population(sample):
    source, config, output = sample
    protocol = load_protocol(config)
    protocol["dataset"]["expected"].update(queries=3, isolated_queries=0)
    data.write_json(config, protocol)
    with pytest.raises(ValueError, match="dataset counts differ"):
        data.prepare_bundle(source, config, output)


def test_low_disk_fails_before_any_directory_write(sample, monkeypatch):
    source, config, output = sample
    output = output / "nested"
    monkeypatch.setattr(data.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    with pytest.raises(OSError, match="insufficient free space"):
        data.prepare_bundle(source, config, output)
    assert not output.parent.exists()


def test_output_budget_fails_before_directory_write(sample):
    source, config, output = sample
    protocol = load_protocol(config)
    protocol["storage"]["max_bundle_bytes"] = 100
    data.write_json(config, protocol)
    with pytest.raises(ValueError, match="estimated bundle exceeds"):
        data.prepare_bundle(source, config, output)
    assert not output.exists()


def test_existing_output_is_preserved(sample):
    source, config, output = sample
    output.mkdir()
    sentinel = output / "my-results"
    sentinel.write_text("keep")
    with pytest.raises(FileExistsError):
        data.prepare_bundle(source, config, output)
    assert sentinel.read_text() == "keep"


def test_partial_write_is_cleaned_and_not_published(sample, monkeypatch):
    source, config, output = sample

    def fail_after_first_write(*args, **kwargs):
        raise OSError("simulated full disk")

    monkeypatch.setattr(data.np, "save", fail_after_first_write)
    with pytest.raises(OSError, match="simulated full disk"):
        data.prepare_bundle(source, config, output)
    assert not output.exists()
    assert not list(output.parent.glob(".output.p1-*"))


def test_all_preregistered_searches_include_defaults():
    protocol = load_protocol(ROOT / "configs/attrsc_lmarena_streaming_v2.json")
    for method in METHODS:
        configs = configurations(protocol, method)
        assert len(configs) == 12
        assert protocol["methods"][method]["parameters"] in configs


@pytest.mark.parametrize(("key", "value"), [
    ("extra_historical_qa", True), ("task_trained_checkpoint", True), ("future_query_access", True),
    ("feedback", "all_gold"), ("score_from_position", 512), ("passes_per_run", 2),
    ("event_order", ["update", "decide", "score", "authorized_feedback"]), ("seeds", [42, 42, 44]),
])
def test_invalid_stream_contract_rejected(key, value):
    protocol = load_protocol(ROOT / "configs/attrsc_lmarena_streaming_v2.json")
    protocol["stream"][key] = value
    with pytest.raises(ValueError, match="invalid protocol"):
        validate_protocol(protocol)


def test_p2_runner_consumes_the_verified_full_p1_sequence(sample):
    from benchmarks.lmarena_stream.contracts import Decision, PolicyStep, UpdateReport
    from benchmarks.lmarena_stream.engine import EvaluationFailure
    from benchmarks.lmarena_stream.runner import BundleSource
    from benchmarks.lmarena_stream.scoring import CosineAnswerScorer, GenerationEstimator

    source_dir, config, output = sample
    data.prepare_bundle(source_dir, config, output)
    source = BundleSource(output)
    received = []

    class AllMiss:
        def initialize(self, seed):
            return UpdateReport()

        def decide(self, query):
            received.append(query)
            return PolicyStep(Decision("miss"))

        def update(self, event):
            assert event.feedback.canonical_answer == f"canonical answer {event.query.query_id}"
            return UpdateReport()

    def no_embedding(text):
        raise AssertionError("canonical replay should not invoke an encoder")

    estimator = GenerationEstimator(lambda _: 1, lambda _: 1, model="test", tokenizer="test")
    scorer = CosineAnswerScorer(no_embedding)
    for seed in (42, 43, 44):
        received.clear()
        result = source.engine(seed, scorer=scorer, estimator=estimator).run(AllMiss, seed=seed)
        assert result.summary["requests"] == result.summary["misses"] == 6
        assert [query.query_id for query in received] == np.load(output / f"order_seed_{seed}.npy").tolist()
        assert all(query.prompt == f"query {query.query_id}" for query in received)
    with pytest.raises(ValueError, match="frozen query order seed"):
        source.engine(42, scorer=scorer, estimator=estimator).run(AllMiss, seed=43)
    with pytest.raises(ValueError, match="scorer differs"):
        source.engine(42, scorer=CosineAnswerScorer(no_embedding, dimensions=2), estimator=estimator)
    with pytest.raises(ValueError, match="seed absent"):
        source.engine(99, scorer=scorer, estimator=estimator)
    order = np.load(output / "order_seed_42.npy", allow_pickle=False)
    np.save(output / "order_seed_42.npy", order[::-1], allow_pickle=False)
    received.clear()
    with pytest.raises(EvaluationFailure) as failure:
        source.engine(42, scorer=scorer, estimator=estimator).run(AllMiss, seed=42)
    assert failure.value.phase == "input" and not received
