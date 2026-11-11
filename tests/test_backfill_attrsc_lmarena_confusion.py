"""Causality and data-only decoding checks for the independent offline audit."""

import importlib.util
from pathlib import Path
import struct

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("backfill_confusion", Path(__file__).resolve().parents[1] / "scripts/backfill_attrsc_lmarena_confusion.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_availability_uses_prior_admissions_per_method_not_future_or_self():
    # Query 0 has only a future equivalent; query 2 can reuse query 1 for
    # method A only. Query 3 must search beyond the first reference block.
    v = np.array([[1., 0., 0.], [0., 1., 0.], [0., 1., 0.], [0., 1., 0.], [1., 0., 0.]])
    a = np.array([False, True, True, True, True])
    b = np.array([True, False, True, True, True])
    w, s = audit.availability(v, np.arange(5), [a, b], batch_size=2, reference_block=1)
    assert w[0].tolist() == [-1, -1, 1, 1, -1]
    assert w[1].tolist() == [-1, -1, -1, 2, 0]
    assert s[0, 2] == 1.


def test_availability_checks_full_answer_space_and_inclusive_boundary():
    v = np.array([[1., 0.], [.8, .6], [0., 1.]])
    w, _ = audit.availability(v, np.arange(3), [np.ones(3, dtype=bool)], batch_size=3)
    assert w.tolist() == [[-1, 0, -1]]


def test_identical_text_shortcut_and_empty_cache():
    v = np.eye(3)
    w, s = audit.availability(v, np.array([0, 0, 1]), [np.ones(3, bool), np.zeros(3, bool)])
    assert w[0].tolist() == [-1, 0, -1]
    assert np.all(w[1] == -1)
    assert s[0, 1] == 1.


@pytest.mark.parametrize("batch_size,reference_block", [(1, 1), (7, 8), (64, 2048)])
def test_block_search_matches_independent_scalar_oracle(batch_size, reference_block):
    rng = np.random.default_rng(52)
    v = rng.normal(size=(80, 9))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    v[12] = v[3]
    groups = np.arange(80)
    groups[21] = groups[5]
    masks = [rng.random(80) < .7, rng.random(80) < .5]
    expected = np.full((2, 80), -1)
    for method, mask in enumerate(masks):
        for row in range(80):
            if mask[row]:
                eligible = [col for col in range(row) if mask[col] and
                            (groups[row] == groups[col] or np.dot(v[row], v[col]) >= .8)]
                if eligible:
                    expected[method, row] = eligible[0]
    actual, _ = audit.availability(v, groups, masks, batch_size=batch_size, reference_block=reference_block)
    np.testing.assert_array_equal(actual, expected)


def test_non_executable_decoder_rejects_reduce():
    with pytest.raises(ValueError, match="unsupported.*REDUCE"):
        audit.decode_point(b"\x80\x04)R.")


def test_non_executable_decoder_rejects_unknown_class():
    with pytest.raises(ValueError, match="unexpected global"):
        audit.decode_point(b"\x80\x04\x8c\x02os\x8c\x06system\x93.")


def test_point_key_matches_existing_integer_encoding():
    import base64
    assert base64.b64decode(audit.point_key(42)) == b"\x80\x04K*."
    assert audit.point_key(1000) == "gASVBAAAAAAAAABN6AMu"
    assert audit.point_key(113858) == "gASVBgAAAAAAAABKwrwBAC4="


def point_fixture():
    def text(value):
        encoded = value.encode()
        return b"\x8c" + bytes([len(encoded)]) + encoded
    # Passive PointStruct state in the same documented container format.
    header = b"\x80\x04" + text("qdrant_client.http.models.models") + text("PointStruct") + b"\x93)\x81}"
    header += text("__dict__") + b"}(" + text("id") + b"K\x03" + text("vector") + b"}" + text("") + b"]"
    numeric = b""
    for start in range(0, 4096, 1000):
        numeric += b"(" + b"".join(b"G" + struct.pack(">d", i / 4096) for i in range(start, min(start + 1000, 4096))) + b"e"
    return header + numeric + b"s" + text("payload") + b"}" + text("text") + text("answer") + b"sus b.".replace(b" ", b"")


def test_passive_point_decoder_preserves_vector_and_payload():
    point = audit.decode_point(point_fixture())
    assert point["id"] == 3
    assert point["payload"]["text"] == "answer"
    np.testing.assert_array_equal(point["vector"][""], np.arange(4096) / 4096)


def test_numeric_decoder_rejects_corrupt_vector_opcode():
    blob = point_fixture()
    position = blob.index(b"G" + struct.pack(">d", 0.))
    with pytest.raises(ValueError, match="numeric vector opcode"):
        audit.decode_point(blob[:position + 9] + b"R" + blob[position + 10:])


def test_consistent_rescore_changes_token_credit_with_hit_labels():
    path = Path(__file__).resolve().parents[1] / "scripts/rescore_attrsc_lmarena_confusion.py"
    spec = importlib.util.spec_from_file_location("consistent_rescore", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    events = [
        {"position": 0, "query_id": 0, "kind": "miss"},
        {"position": 1, "query_id": 1, "kind": "hit", "candidate_entry_id": "cache:0",
         "score": {"equivalent": False, "similarity": .7}, "baseline_estimate": {"input_tokens": 20, "output_tokens": 80}},
        {"position": 2, "query_id": 2, "kind": "hit", "candidate_entry_id": "cache:0",
         "score": {"equivalent": True, "similarity": .9}, "baseline_estimate": {"input_tokens": 10, "output_tokens": 20}},
        {"position": 3, "query_id": 3, "kind": "miss"}]
    prior = [{"position": i, "query_id": i, "outcome": outcome} for i, outcome in enumerate(["tn", "fp", "tp", "fn"])]
    vectors = np.array([[1., 0.], [1., 0.], [0., 1.], [1., 0.]])
    original = {"requests": 4, "hits": 2, "correct_hits": 1, "actual_extra_llm_tokens": 7, "net_tokens_per_request": 23/4}
    result, rows = module.rescore(events, prior, vectors, {i:i for i in range(4)}, {i:str(i) for i in range(4)}, original)
    assert result["counts"] == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}
    assert result["changed_hit_labels"] == 2
    assert result["net_correct_hit_token_savings"] == 93
    assert result["net_tokens_saved_per_query"] == 93/4
    assert [row["outcome"] for row in rows] == ["tn", "tp", "fp", "fn"]
