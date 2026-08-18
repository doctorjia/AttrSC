"""Tests for ``attrsc.encoders.ollama_embedder.OllamaEmbedder``.

Real Ollama traffic is not required: the OpenAI client is monkey-patched
at the ``openai.OpenAI`` namespace with a fake that returns canned
embedding responses, mirroring ``HashEchoLLM``'s deterministic offline
strategy in ``test_pipeline``.
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from attrsc.encoders import ollama_embedder as ollama_embedder_mod
from attrsc.encoders.ollama_embedder import OllamaEmbedder


class _FakeEmbeddingsAPI:
    """Minimal stand-in for ``client.embeddings``."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.last_kwargs: dict | None = None

    def create(self, *, model, input):
        self.last_kwargs = {"model": model, "input": input}
        # Deterministic, distinct, non-trivial vectors: (i+1)-th dim set to 1.
        n = len(input)
        arr = np.zeros((n, self.dim), dtype=np.float32)
        for i in range(n):
            arr[i, i % self.dim] = 1.0
        # Wrap in pydantic-ish shape with .embedding attribute.
        data = [SimpleNamespace(embedding=row.tolist()) for row in arr]
        return SimpleNamespace(data=data)


class _FakeEmbeddingsClient:
    def __init__(self, dim: int = 16) -> None:
        self.embeddings = _FakeEmbeddingsAPI(dim=dim)


@pytest.fixture
def fake_openai_client(monkeypatch):
    """Patch ``openai.OpenAI`` so instantiating it returns our fake client."""

    fake = _FakeEmbeddingsClient(dim=16)

    def fake_factory(*args, **kw):
        return fake

    mod_openai = importlib.import_module("openai")
    monkeypatch.setattr(mod_openai, "OpenAI", fake_factory, raising=True)
    return fake


def test_dim_default_lookup_for_qwen3_embedding_8b():
    e = OllamaEmbedder(model="qwen3-embedding:8b")
    assert e.dim == 4096


def test_dim_explicit_override():
    e = OllamaEmbedder(model="qwen3-embedding:8b", dim=1024)
    assert e.dim == 1024


def test_dim_unknown_model_falls_back_to_4096():
    e = OllamaEmbedder(model="weird-untagged-model")
    assert e.dim == 4096


def test_encode_single_string_returns_1d_normalised(monkeypatch, fake_openai_client):
    e = OllamaEmbedder(model="qwen3-embedding:8b", base_url="http://x/v1")

    out = e.encode("hello world")

    # Single string → 1-D array of size 16 (fake dimension).
    assert isinstance(out, np.ndarray)
    assert out.ndim == 1
    assert out.shape == (16,)
    # L2-normalised
    norm = float(np.linalg.norm(out))
    assert abs(norm - 1.0) < 1e-6
    # Request went through with our model tag
    assert fake_openai_client.embeddings.last_kwargs["model"] == "qwen3-embedding:8b"
    assert fake_openai_client.embeddings.last_kwargs["input"] == ["hello world"]


def test_encode_list_returns_2d_normalised(monkeypatch, fake_openai_client):
    e = OllamaEmbedder(model="qwen3-embedding:8b")

    out = e.encode(["a", "b", "c"])

    assert out.ndim == 2
    assert out.shape == (3, 16)
    # Each row L2-normalised
    for row in out:
        assert abs(float(np.linalg.norm(row)) - 1.0) < 1e-6


def test_encode_batches_inputs_across_calls(monkeypatch, fake_openai_client):
    """Inputs larger than batch_size should be split into two API calls."""

    e = OllamaEmbedder(model="qwen3-embedding:8b", batch_size=2)

    calls: list[list[str]] = []
    orig_create = fake_openai_client.embeddings.create

    def recording_create(**kw):
        calls.append(list(kw["input"]))
        return orig_create(**kw)

    monkeypatch.setattr(fake_openai_client.embeddings, "create", recording_create)

    out = e.encode(["w", "x", "y", "z", "w"])

    assert calls == [["w", "x"], ["y", "z"], ["w"]]
    assert out.shape == (5, 16)


def test_encode_normalize_false_skips_normalisation(monkeypatch, fake_openai_client):
    e = OllamaEmbedder(
        model="qwen3-embedding:8b",
        dim=16,
        normalize=False,
    )

    out = e.encode("a")  # single string → 1D vector

    # raw rows from fake are unit vectors already; confirm no normalisation
    # was applied (the second run with normalize=True would produce the
    # same matrix here, so just sanity-check shape and dtype).
    assert out.ndim == 1
    assert out.dtype == np.float32


def test_get_client_is_lazy(monkeypatch, fake_openai_client):
    """No HTTP client is constructed until ``encode`` is called."""

    # Reset the module's _get_client-side state by giving a fresh embedder.
    sentinel_calls = {"n": 0}

    def counting_factory(*args, **kw):
        sentinel_calls["n"] += 1
        return fake_openai_client

    mod_openai = importlib.import_module("openai")
    monkeypatch.setattr(mod_openai, "OpenAI", counting_factory)

    e = OllamaEmbedder(model="qwen3-embedding:8b")
    _ = e.dim  # property access must NOT touch the API
    assert sentinel_calls["n"] == 0
    _ = e.encode("hi")
    assert sentinel_calls["n"] == 1


def test_module_imports_cleanly():
    """Sanity check: ``attrsc.encoders.ollama_embedder`` exists and is importable."""
    assert hasattr(ollama_embedder_mod, "OllamaEmbedder")
