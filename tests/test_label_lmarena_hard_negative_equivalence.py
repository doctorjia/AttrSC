from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.label_lmarena_hard_negative_equivalence import (
    Pair,
    QAItem,
    append_checkpoint,
    build_user_prompt,
    iter_pairs,
    iter_parallel_results,
    judge_with_retries,
    load_checkpoint,
    normalize_ollama_url,
    parse_equivalent,
    write_labeled_parquet,
)


def source_table(id_sets: list[int]) -> pa.Table:
    size = len(id_sets)
    return pa.table(
        {
            "id": pa.array(range(1, size + 1), type=pa.int64()),
            "prompt": [f"question {index}" for index in range(size)],
            "ID_Set": pa.array(id_sets, type=pa.int64()),
            "dataset_name": ["test"] * size,
            "response_gpt-4.1-nano": [f"answer {index}" for index in range(size)],
            "query_sim": pa.array([0.9] * size, type=pa.float32()),
            "answer_sim": pa.array([0.5] * size, type=pa.float32()),
        }
    )


def test_iter_pairs_crosses_arrow_batches_and_validates_pair_size(tmp_path: Path) -> None:
    valid = tmp_path / "valid.parquet"
    pq.write_table(source_table([10, 10, 20, 20]), valid, row_group_size=3)
    pairs = list(iter_pairs(valid, batch_size=3))
    assert [(pair.id_set, pair.first.row_id, pair.second.row_id) for pair in pairs] == [
        (10, 1, 2),
        (20, 3, 4),
    ]

    invalid = tmp_path / "invalid.parquet"
    pq.write_table(source_table([10, 10, 10, 10]), invalid)
    with pytest.raises(ValueError, match="more than two"):
        list(iter_pairs(invalid))


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"equivalent": 1}', 1),
        ('{"equivalent":"0"}', 0),
        ("explanation then {'equivalent': 1}", 1),
    ],
)
def test_parse_equivalent(content: str, expected: int) -> None:
    assert parse_equivalent(content) == expected


@pytest.mark.parametrize(
    "content",
    ['{"equivalent": 2}', '{"equivalent": 1, "reason": "x"}', "equivalent=yes"],
)
def test_parse_equivalent_rejects_invalid_output(content: str) -> None:
    with pytest.raises(ValueError):
        parse_equivalent(content)


def test_checkpoint_resume_and_final_parquet(tmp_path: Path) -> None:
    source = tmp_path / "source.parquet"
    checkpoint = tmp_path / "labels.jsonl"
    output = tmp_path / "output.parquet"
    pq.write_table(source_table([10, 10, 20, 20]), source, row_group_size=2)
    pairs = list(iter_pairs(source))
    append_checkpoint(checkpoint, pairs[0], 1, "qwen3.5:9b")
    append_checkpoint(checkpoint, pairs[1], 0, "qwen3.5:9b")

    labels = load_checkpoint(checkpoint, "qwen3.5:9b")
    assert labels == {10: 1, 20: 0}
    write_labeled_parquet(source, output, labels, "is_equivalent")
    result = pq.read_table(output)
    assert result["is_equivalent"].type == pa.int8()
    assert result["is_equivalent"].to_pylist() == [1, 1, 0, 0]
    assert result.column_names[-1] == "is_equivalent"

    checkpoint.write_bytes(checkpoint.read_bytes() + b'{"ID_Set":')
    assert load_checkpoint(checkpoint, "qwen3.5:9b") == labels
    assert checkpoint.read_text(encoding="utf-8").endswith("\n")


def test_checkpoint_rejects_model_mixing(tmp_path: Path) -> None:
    checkpoint = tmp_path / "labels.jsonl"
    checkpoint.write_text(
        json.dumps(
            {"ID_Set": 1, "is_equivalent": 0, "model": "another-model"}
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="checkpoint uses model"):
        load_checkpoint(checkpoint, "qwen3.5:9b")


def test_normalize_ollama_url() -> None:
    assert normalize_ollama_url("0.0.0.0:6388") == "http://127.0.0.1:6388"
    assert normalize_ollama_url("http://localhost:11434/v1") == "http://localhost:11434"


def test_user_prompt_repeats_guardrail_after_quoted_data() -> None:
    pair = Pair(1, QAItem(1, "q1", "a1"), QAItem(2, "q2", "a2"))
    prompt = build_user_prompt(pair, prompt_limit=100, answer_limit=100)
    assert prompt.index('"qa_item_2"') < prompt.index("END OF QUOTED QA DATA")
    assert prompt.rstrip().endswith(
        'Return exactly {"equivalent":0} or {"equivalent":1}, with no other text.'
    )


def test_parallel_results_are_bounded_and_complete() -> None:
    active = 0
    peak = 0

    def worker(value: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            return value * 10
        finally:
            active -= 1

    results = dict(iter_parallel_results(range(20), worker, workers=4))
    assert results == {value: value * 10 for value in range(20)}
    assert 1 <= peak <= 4


def test_parallel_results_validate_capacity() -> None:
    with pytest.raises(ValueError, match="at least workers"):
        list(iter_parallel_results([1], lambda value: value, workers=4, max_in_flight=2))


def test_judge_distributes_pairs_deterministically(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_request(pair: Pair, *, api_root: str, **_: object) -> int:
        seen.append(api_root)
        return pair.id_set % 2

    monkeypatch.setattr(
        "scripts.label_lmarena_hard_negative_equivalence.ollama_request", fake_request
    )
    roots = ("http://one", "http://two", "http://three")
    for id_set in range(1, 7):
        pair = Pair(id_set, QAItem(id_set * 2, "q", "a"), QAItem(id_set * 2 + 1, "q", "a"))
        result = judge_with_retries(
            pair,
            api_roots=roots,
            model="qwen3.5:9b",
            timeout=1,
            prompt_limit=10,
            answer_limit=10,
            num_ctx=32,
            max_retries=1,
            retry_base_seconds=0,
        )
        assert result == id_set % 2
    assert seen == ["http://two", "http://three", "http://one"] * 2


def test_judge_retries_with_smaller_long_text_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limits: list[tuple[int, int]] = []

    def fake_request(
        pair: Pair,
        *,
        prompt_limit: int,
        answer_limit: int,
        **_: object,
    ) -> int:
        limits.append((prompt_limit, answer_limit))
        if len(limits) < 4:
            raise ValueError("not JSON")
        return 0

    monkeypatch.setattr(
        "scripts.label_lmarena_hard_negative_equivalence.ollama_request", fake_request
    )
    monkeypatch.setattr(
        "scripts.label_lmarena_hard_negative_equivalence.time.sleep", lambda _: None
    )
    pair = Pair(7, QAItem(13, "q", "a"), QAItem(14, "q", "a"))
    assert (
        judge_with_retries(
            pair,
            api_roots=("http://one",),
            model="qwen3.5:9b",
            timeout=1,
            prompt_limit=8000,
            answer_limit=12000,
            num_ctx=16384,
            max_retries=4,
            retry_base_seconds=0,
        )
        == 0
    )
    assert limits == [(8000, 12000), (3000, 5000), (3000, 5000), (1000, 1500)]
