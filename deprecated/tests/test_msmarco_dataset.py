from __future__ import annotations

import json
import sys
from types import SimpleNamespace

from data_pipeline.common import DEFAULT_DATASET, build_loader
from data_pipeline.load_msmarco import HF_CONFIG, HF_DATASET_ID, load_msmarco
from scripts.prepare_msmarco import _load_paraphrases, _template


def test_msmarco_is_primary_loader() -> None:
    assert DEFAULT_DATASET == "msmarco"
    assert build_loader() is load_msmarco
    assert build_loader("crag").__name__ == "load_crag"


def test_msmarco_loader_uses_huggingface_cache_and_maps_fields(monkeypatch, tmp_path) -> None:
    calls = []
    rows = [{
        "query_id": 17,
        "query": "What is AttrSC?",
        "answers": [],
        "wellFormedAnswers": ["An attribute-aware semantic cache", "[]"],
        "passages": {
            "passage_text": ["first passage", "second passage"],
            "url": ["https://example.test/source"],
        },
        "query_type": "description",
    }]

    def fake_load_dataset(dataset_id, config, *, split, cache_dir):
        calls.append((dataset_id, config, split, cache_dir))
        return rows

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fake_load_dataset))
    examples = list(load_msmarco(path=str(tmp_path), split="validation"))

    assert calls == [(HF_DATASET_ID, HF_CONFIG, "validation", str(tmp_path))]
    assert len(examples) == 1
    assert examples[0].qid == "17"
    assert examples[0].answers == ["An attribute-aware semantic cache"]
    assert examples[0].contexts == [
        "https://example.test/source: first passage",
        "second passage",
    ]
    assert examples[0].meta == {"query_type": "description"}


def test_prepare_msmarco_preserves_source_passages(tmp_path) -> None:
    source = tmp_path / "paraphrases.jsonl"
    rows = [
        {
            "original_qid": "q1",
            "original_question": "What is a corporation?",
            "answers": ["A legal entity"],
            "contexts": ["source passage"],
            "para_idx": 1,
            "paraphrase": "How is a corporation defined?",
        },
        {
            "original_qid": "q1",
            "original_question": "What is a corporation?",
            "answers": ["A legal entity"],
            "contexts": ["source passage"],
            "para_idx": 0,
            "paraphrase": "What does corporation mean?",
        },
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))

    warmup, paraphrases = _load_paraphrases(source)

    assert warmup["q1"]["contexts"] == ["source passage"]
    assert [index for index, _ in paraphrases["q1"]] == [0, 1]
    assert _template("What is a corporation?") == "what is"
