from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
QdrantClient = pytest.importorskip("qdrant_client").QdrantClient

from scripts.embed_lmarena_qdrant import (
    ImportConfig,
    NaNResilientOllamaEmbedder,
    import_embeddings,
)


class FakeEmbedder:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.seen.extend(texts)
        vectors = []
        for text in texts:
            raw = np.array([len(text), sum(map(ord, text)) % 17 + 1, 1.0], dtype=np.float32)
            vectors.append(raw / np.linalg.norm(raw))
        return np.stack(vectors)


class NaNFakeEmbedder:
    def encode(self, texts):
        if isinstance(texts, str):
            if texts == "bad text":
                raise RuntimeError("failed to encode response: json: unsupported value: NaN")
            raw = np.array([len(texts) + 1, 2.0, 1.0], dtype=np.float32)
            return raw / np.linalg.norm(raw)
        if "bad text" in texts:
            raise RuntimeError("failed to encode response: json: unsupported value: NaN")
        return np.stack([self.encode(text) for text in texts])


def _write_parquet(path: Path) -> None:
    pq.write_table(
        pa.table(
            {
                "id": ["sample-a", "sample-b", "sample-c"],
                "model_a": ["a", "a", "a"],
                "model_b": ["b", "b", "b"],
                "winner": ["model_a", "tie", "both_bad"],
                "evaluation_session_id": ["s1", "s2", "s3"],
                "evaluation_order": [1, 2, 3],
                "question": ["first question", "second question", "third question"],
                "answer": ["first answer", "second answer", "third answer"],
                "selected_side": ["a", "a", "b"],
                "selected_model": ["a", "a", "b"],
                "language": ["en", "en", "en"],
                "is_code": [False, False, False],
                "timestamp": [None, None, None],
                "quality": ["good", "good", "bad"],
            }
        ),
        path,
    )


def _config(tmp_path: Path, parquet: Path, max_rows: int | None) -> ImportConfig:
    store = tmp_path / "qdrant"
    return ImportConfig(
        parquet=parquet,
        qdrant_path=store,
        qdrant_url=None,
        manifest_path=store / "import_manifest.json",
        model="fake-qwen3",
        base_url=None,
        vector_dim=3,
        query_collection="queries",
        answer_collection="answers",
        batch_size=2,
        retries=0,
        include_text_payload=True,
        max_rows=max_rows,
        recreate=False,
    )


def test_import_writes_paired_collections_and_payloads(tmp_path: Path) -> None:
    parquet = tmp_path / "rows.parquet"
    _write_parquet(parquet)

    manifest = import_embeddings(_config(tmp_path, parquet, None), FakeEmbedder())

    assert manifest["status"] == "complete"
    assert manifest["completed_rows"] == 3
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    try:
        assert client.count("queries", exact=True).count == 3
        assert client.count("answers", exact=True).count == 3
        query = client.retrieve("queries", ids=[2], with_payload=True, with_vectors=True)[0]
        answer = client.retrieve("answers", ids=[2], with_payload=True, with_vectors=True)[0]
        assert query.payload["text"] == "third question"
        assert query.payload["sample_id"] == "sample-c"
        assert query.payload["role"] == "query"
        assert answer.payload["text"] == "third answer"
        assert answer.payload["role"] == "answer"
        assert np.isclose(np.linalg.norm(query.vector), 1.0)
    finally:
        client.close()


def test_import_resumes_from_partial_manifest(tmp_path: Path) -> None:
    parquet = tmp_path / "rows.parquet"
    _write_parquet(parquet)
    first_embedder = FakeEmbedder()

    first = import_embeddings(_config(tmp_path, parquet, 2), first_embedder)
    assert first["status"] == "partial"
    assert first["completed_rows"] == 2

    second_embedder = FakeEmbedder()
    second = import_embeddings(_config(tmp_path, parquet, None), second_embedder)
    assert second["status"] == "complete"
    assert second["completed_rows"] == 3
    assert second_embedder.seen == ["third question", "third answer"]

    saved = json.loads((tmp_path / "qdrant/import_manifest.json").read_text())
    assert saved["query_points"] == 3
    assert saved["answer_points"] == 3


def test_nan_resilient_embedder_uses_normalized_chunk_mean() -> None:
    resets: list[bool] = []
    embedder = NaNResilientOllamaEmbedder(
        NaNFakeEmbedder(),
        "fake-qwen3",
        reset_runner=lambda: resets.append(True),
        chunk_chars=4,
    )

    vectors = embedder.encode(["fine", "bad text"])

    assert vectors.shape == (2, 3)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert embedder.last_fallback_indices == {1}
    assert len(resets) == 2
