"""Sentence-transformer encoder (BGE-base by default) + OpenAI API fallback."""

from __future__ import annotations

from typing import Iterable

import numpy as np


class TextEncoder:
    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        device: str = "auto",
        batch_size: int = 64,
        max_length: int = 256,
        normalize: bool = True,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.normalize = normalize
        self._device = self._resolve_device(device)
        self._model = None  # lazy

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self._device)
            self._model.max_seq_length = self.max_length
        return self._model

    @property
    def dim(self) -> int:
        return self._load().get_sentence_embedding_dimension()

    def encode(self, texts: str | Iterable[str]) -> np.ndarray:
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        m = self._load()
        emb = m.encode(
            items,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return emb[0] if single else emb


class OpenAIEmbedding:
    """OpenAI-compatible embedding API (e.g. OpenAI, MiniMax via OpenAI compat layer)."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        batch_size: int = 64,
        normalize: bool = True,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.normalize = normalize
        self._client = None
        self._api_key = api_key or ("OPENAI_API_KEY" if api_key is None else api_key)
        self._base_url = base_url
        self._total_tokens: int = 0  # cumulative embedding token count

    @property
    def dim(self) -> int:
        """Return embedding dimension based on model."""
        dims = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }
        return dims.get(self.model, 1536)

    def _get_client(self):
        if self._client is None:
            import os

            api_key = os.environ.get(self._api_key) or os.environ.get("OPENAI_API_KEY", "")
            from openai import OpenAI

            self._client = OpenAI(api_key=api_key, base_url=self._base_url)
        return self._client

    def encode(self, texts: str | Iterable[str]) -> np.ndarray:
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)

        client = self._get_client()
        response = client.embeddings.create(
            input=items,
            model=self.model,
        )
        if response.usage:
            self._total_tokens += response.usage.total_tokens

        embeddings = [item.embedding for item in response.data]
        result = np.array(embeddings, dtype=np.float32)

        if self.normalize:
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            result = result / (norms + 1e-8)

        return result[0] if single else result
