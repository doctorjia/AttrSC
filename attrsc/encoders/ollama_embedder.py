"""Ollama-backed text embedder.

Talks to a local Ollama server (default ``http://localhost:11434``) and
delegates text encoding to whatever Ollama embedding model is selected —
this project's default is ``qwen3-embedding:8b`` (Qwen3 Embedding
family, 8B parameters, ``4096``-dim vectors by default).

The shape mirrors ``TextEncoder``: a ``dim`` property plus an ``encode()``
method that accepts either a single string or an iterable of strings and
returns a ``np.ndarray`` of shape ``(dim,)`` or ``(n, dim)``,
L2-normalised when ``normalize=True`` (matching the convention used by
both ``TextEncoder`` and ``OpenAIEmbedding``).

When the environment variable ``OLLAMA_HOST`` is set (system-level Ollama
installations sometimes run on a non-default port — e.g. ``6388`` on
this project), the embedder automatically derives its OpenAI-compat
endpoint from it.  Explicit ``base_url`` arguments always win.
"""

from __future__ import annotations

import os
from typing import Any, Iterable

import numpy as np


# Default embedding dimension for the project's primary model
# (``qwen3-embedding:8b``).  When the embedder is asked for ``.dim``
# without ever making an HTTP call (e.g. tests / cache sizing), this
# pre-set answer avoids waiting on a real probe.  Override via the
# ``dim`` kwarg in the constructor if a different Ollama embedding
# model is used.
_DEFAULT_DIMS = {
    "qwen3-embedding:8b": 4096,
    "qwen3-embedding:4b": 2560,
    "qwen3-embedding:0.6b": 1024,
    "nomic-embed-text": 768,
    "mxbai-embed-large": 1024,
    "snowflake-arctic-embed": 1024,
}


class OllamaEmbedder:
    """Text embedder that calls a local Ollama ``/v1/embeddings`` endpoint.

    Parameters
    ----------
    model : str
        Ollama model tag, e.g. ``"qwen3-embedding:8b"``.
    base_url : str
        Root URL of the Ollama OpenAI-compatible endpoint.  Defaults to
        ``http://localhost:11434/v1``.
    api_key_env : str | None
        Optional API key env var; Ollama ignores the value but the OpenAI
        client rejects empty strings, so we fall back to a non-empty
        placeholder if the env var is unset.
    dim : int | None
        Override for the embedding dimension.  If ``None`` (default),
        the constructor looks up ``model`` in ``_DEFAULT_DIMS`` and falls
        back to ``4096`` if the model is unknown — chosen so a fresh
        import does not block on a real probe.
    batch_size : int
        Maximum number of texts encoded in a single HTTP call.  Ollama
        accepts up to 8192 inputs per request; we cap lower to keep a
        single request latency-bounded.
    normalize : bool
        If True (default), L2-normalise rows of the returned matrix.
    timeout : float
        Per-request socket timeout, in seconds.
    """

    def __init__(
        self,
        model: str = "qwen3-embedding:8b",
        base_url: str | None = None,
        api_key_env: str | None = None,
        dim: int | None = None,
        batch_size: int = 64,
        normalize: bool = True,
        timeout: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        from attrsc.llm.ollama import _default_base_url

        self.model = model
        self.base_url = (base_url if base_url else _default_base_url()).rstrip("/")
        self.api_key_env = api_key_env
        self.batch_size = batch_size
        self.normalize = normalize
        self.timeout = timeout
        self.max_retries = max_retries
        self._dim = dim if dim is not None else _DEFAULT_DIMS.get(model, 4096)
        self._client: Any = None

    @property
    def dim(self) -> int:
        """Embedding dimension.  Looked up from ``_DEFAULT_DIMS``; pass ``dim=`` to override."""
        return int(self._dim)

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            api_key = "ollama"
            if self.api_key_env:
                v = os.environ.get(self.api_key_env)
                if v:
                    api_key = v
            self._client = OpenAI(
                api_key=api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
        return self._client

    def encode(self, texts: str | Iterable[str]) -> np.ndarray:
        """Encode one string or many strings to ``np.ndarray``.

        Single-string input returns shape ``(dim,)``; iterable input
        returns shape ``(n, dim)``.  Both are L2-normalised when
        ``self.normalize`` is True.
        """
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)

        client = self._get_client()

        # Ollama's /v1/embeddings accepts a list of inputs and returns an
        # OpenAI-shaped response; we encode in chunks to keep latency
        # bounded and stay below Ollama's input length limits per call.
        chunks: list[np.ndarray] = []
        for start in range(0, len(items), self.batch_size):
            batch = items[start : start + self.batch_size]
            resp = client.embeddings.create(model=self.model, input=batch)
            chunk = np.array([d.embedding for d in resp.data], dtype=np.float32)
            chunks.append(chunk)

        if not chunks:
            result = np.zeros((0, self.dim), dtype=np.float32)
        elif len(chunks) == 1:
            result = chunks[0]
        else:
            result = np.concatenate(chunks, axis=0)

        if self.normalize and result.size:
            norms = np.linalg.norm(result, axis=-1, keepdims=True)
            result = result / (norms + 1e-12)

        if single and result.shape[0] >= 1:
            return result[0]
        return result
