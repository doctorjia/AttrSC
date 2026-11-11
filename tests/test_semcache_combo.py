from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from attrsc.cache.attrsc import AttrSC, LookupState
from attrsc.decompose.schema import AttrType, Decomposition, EntitySubGoal, SemanticSubGoal
from attrsc.pipeline import build_cache_entry
from baseline.cortex import CortexWrapper
from baseline.krites import KritesWrapper
from benchmarks.semcache_combo import (
    CosineIndex, CurrentEncoder, DocumentMemo, FastAttrSC, FastCortex, FastKrites,
    JournalJudge, audit_rows, event_metrics,
)


class Encoder:
    def __init__(self, vectors):
        self.vectors = vectors

    def encode(self, text, **kwargs):
        return self.vectors[text]


class Judge:
    def generate(self, prompt, **kwargs):
        return SimpleNamespace(text="YES", usage={"prompt_tokens": 12, "completion_tokens": 1})


def unit(x):
    a = np.asarray(x, dtype=np.float32)
    return a / np.linalg.norm(a)


def test_index_ties_and_native_scalar_threshold():
    from sklearn.metrics.pairwise import cosine_similarity
    index = CosineIndex()
    rng = np.random.default_rng(42)
    vectors = [unit(rng.normal(size=1024)) for _ in range(350)]
    vectors.append(vectors[17].copy())
    for vector in vectors:
        index.append(vector)
    for query in [vectors[17], unit(rng.normal(size=1024))]:
        scores = [float(cosine_similarity(query[None], v[None])[0, 0]) for v in vectors]
        best, score = index.best(query)
        assert best == int(np.argmax(scores))
        assert score == max(scores)


def test_current_encoder_rejects_unexposed_queries():
    encoder = CurrentEncoder()
    encoder.expose("now", unit([1, 2]))
    with pytest.raises(ValueError, match="currently exposed"):
        encoder.encode("future")


def test_document_memo_preserves_native_decomposition_and_entry(monkeypatch):
    from attrsc.decompose import rule_based
    nlp = rule_based._get_nlp()
    query = "What was Acme Corporation's revenue in 2020?"
    decomposer = rule_based.RuleBasedDecomposer()
    expected = decomposer(query)
    expected_entry = build_cache_entry(query, expected, "replay answer", unit([1, 0]))
    rule_based.extract_predicate.cache_clear()
    rule_based.extract_answer_head.cache_clear()
    monkeypatch.setattr(rule_based, "_NLP", DocumentMemo(nlp))
    actual = decomposer(query)
    actual_entry = build_cache_entry(query, actual, "replay answer", unit([1, 0]))
    assert actual == expected
    for field in ("query_op", "predicate", "has_deictic", "polar_tokens", "answer_head", "content_tokens"):
        assert getattr(actual_entry, field) == getattr(expected_entry, field)
    assert set(actual_entry.buckets) == set(expected_entry.buckets)


def test_cortex_acceleration_matches_native_decisions_and_judges():
    vectors = {"first": unit([1, 0]), "tied": unit([1, 0]),
               "grey": unit([.83, .557763]), "far": unit([0, 1])}
    encoder = Encoder(vectors)
    native = CortexWrapper(capacity=float("inf"), sentence_model=encoder, judge_llm=Judge(), sim_threshold=.85)
    fast = FastCortex(capacity=float("inf"), sentence_model=encoder, judge_llm=Judge(), sim_threshold=.85)
    for query in ("first", "tied"):
        for cache in (native, fast):
            cache.insert(query, query + " answer")
    for query in vectors:
        assert native.lookup(query) == fast.lookup(query)
    assert native.hits == fast.hits
    assert native.misses == fast.misses


def test_krites_static_dynamic_and_promotion_match_native():
    vectors = {"static": unit([1, 0]), "grey": unit([.83, .557763]),
               "dynamic": unit([0, 1])}
    encoder = Encoder(vectors)
    native = KritesWrapper(capacity=float("inf"), sentence_model=encoder, threshold=.85, sigma_min=.82)
    fast = FastKrites(capacity=float("inf"), sentence_model=encoder, threshold=.85, sigma_min=.82)
    for cache in (native, fast):
        cache.current_origin = 7
        cache.insert_static("static", "static answer")
        cache.current_origin = 9
        cache.insert_dynamic("dynamic", "dynamic answer")
    for query in vectors:
        assert native.lookup(query) == fast.lookup(query)
    for cache in (native, fast):
        cache.current_origin = 7
        cache.verify_and_promote("grey", "static", "static answer", Judge())
    assert native.lookup("grey") == fast.lookup("grey")
    assert fast.dynamic_origins[-1] == 7  # the answer's source, not the promotion request
    assert native.promotions == fast.promotions == 1


def test_attrsc_prefilter_keeps_lower_similarity_attribute_survivor():
    vectors = {"Paris": unit([1, 0]), "London": unit([.93, .36756]), "query": unit([1, 0])}
    def decompose(text):
        city = "Paris" if text == "Paris" else "London"
        return Decomposition(raw_query=text, sub_goals=[EntitySubGoal(type=AttrType.ENTITY, value=city),
                                                       SemanticSubGoal(type=AttrType.SEMANTIC, description=text)])
    fast = FastAttrSC(.85, decomposer=decompose)
    native = AttrSC(max_capacity=float("inf"), gate_profile="typed", missing_attribute_policy="compatible")
    for row, query in enumerate(("Paris", "London")):
        fast.lookup(query, vectors[query])
        fast.insert(row, query, query + " answer", vectors[query])
        entry = build_cache_entry(query, decompose(query), query + " answer", vectors[query])
        entry.entry_id = f"combo:{row}"
        native.insert(entry)
    for query in vectors:
        origin, answer, score = fast.lookup(query, vectors[query])
        d = decompose(query)
        expected = native.lookup_two_tier(d.sub_goals, vectors[query], cosine_threshold=.85,
                                         test_content_tokens=d.content_tokens)
        assert (origin is not None) == (expected.state == LookupState.ALL)
        if origin is not None:
            assert answer == expected.chosen_entries[0].answer
            assert score == expected.debug["score"]
    assert fast.lookup("query", vectors["query"])[0] == 1


def test_judge_measures_real_receipts_and_replays_without_new_requests(tmp_path):
    calls = []
    def serve(request):
        calls.append(request)
        return httpx.Response(200, json={"model": "test", "message": {"content": "YES"},
            "prompt_eval_count": 15, "eval_count": 1})
    path = tmp_path / "calls.jsonl"
    for _ in range(2):
        judge = JournalJudge(path, url="http://local", model="test", seed=42, method="cortex",
                             client=httpx.Client(transport=httpx.MockTransport(serve)))
        judge.position = 10
        response = judge.generate("public query and cached answer", system="YES/NO")
        assert response.text == "YES"
        assert judge.calls == 1
        assert judge.input_tokens == 15
        judge.close()
    assert len(calls) == 1


def test_interrupted_judge_usage_is_not_silently_dropped(tmp_path):
    path = tmp_path / "calls.jsonl"
    path.write_text('{"kind":"start","key":"unknown"}\n')
    with pytest.raises(RuntimeError, match="unknown usage"):
        JournalJudge(path, url="http://local", model="test", seed=42, method="cortex")


def test_audit_and_scoring_preserve_conflicting_labels_and_duplicate_ids():
    rows = [{"id": 1, "dataset_name": "amazon_instant_video", "ID_Set": -2,
             "prompt": "one", "response_llama_3_8b": answer} for answer in ("yes", "no")]
    audit = audit_rows(rows)
    assert audit["duplicate_original_id_rows"] == 1
    assert audit["classes_with_different_replay_answers"] == 1
    events = [{"hit": True, "class_match": True, "answer_match": False,
               "source": "amazon_instant_video", "class_available_before_request": True},
              {"hit": False, "class_match": False, "answer_match": False,
               "source": "amazon_instant_video", "class_available_before_request": True}]
    metrics = event_metrics(events)
    assert metrics["class_hit_precision"] == 1
    assert metrics["classification_answer_hit_precision"] == 0
    assert metrics["classification_replay_agreement"] == .5
