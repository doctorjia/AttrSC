"""LLM backend abstractions.

Public API:

- ``LLMBackend``              — abstract base; ``generate(...) -> LLMResponse``
- ``LLMResponse``             — dataclass returned by every backend
- ``HashEchoLLM``             — deterministic offline backend for tests
- ``MockLLM``                 — even simpler stub; emits no useful output
- ``OllamaLLM``               — backend that talks to a local Ollama server
- ``FallbackLLM``             — primary/secondary wrapper with auto-fallback
- ``build_llm(cfg)``          — factory dispatching on ``cfg.backend``
"""

from .base import HashEchoLLM, LLMBackend, LLMResponse, MockLLM, build_llm
from .fallback import FallbackLLM
from .ollama import OllamaLLM

__all__ = [
    "FallbackLLM",
    "HashEchoLLM",
    "LLMBackend",
    "LLMResponse",
    "MockLLM",
    "OllamaLLM",
    "build_llm",
]
