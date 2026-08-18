"""Primary/secondary LLM wrapper.

``FallbackLLM`` is an ``LLMBackend`` that wraps a primary backend and
falls back to a secondary backend when the primary raises an exception
(network error, timeout, 5xx, decode failure, ...).  It records which
backend served each request, exposed via ``stats()`` and ``last_used()``
for observability and tests.

Typical use: an Ollama-served ``qwen3.5:9b`` as primary with an Ollama
served ``deepseek-r1:7b`` as secondary.  The wrapper itself does not
care whether the inner backends are HTTP, local, or stub — anything
implementing ``LLMBackend.generate`` will do.

Failure semantics
-----------------

By default the wrapper falls back when **any** exception escapes the
primary backend.  ``retry_secondary_on`` narrows this to a tuple of
exception classes — for example, ``(requests.exceptions.RequestException,)``
to ignore ``ValueError`` from a primary that completed but produced
malformed output.  An exception that escapes ``secondary`` always
propagates to the caller; the wrapper does not silently swallow
_total_ failures.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

from .base import LLMBackend, LLMResponse


_log = logging.getLogger(__name__)


class FallbackLLM(LLMBackend):
    """Primary/secondary LLM with automatic fallback on errors.

    Parameters
    ----------
    primary : LLMBackend
        First-try backend.
    secondary : LLMBackend
        Backend used when ``primary.generate`` raises an exception.
    label : str | None
        Optional human-readable label exposed in ``stats()``.  Defaults
        to ``"primary"`` / ``"secondary"``.
    retry_secondary_on : tuple[type[BaseException], ...] | None
        If set, only the listed exception classes trigger fallback; any
        other exception from ``primary`` propagates immediately.  If
        ``None`` (default), any ``BaseException`` from ``primary``
        triggers fallback.
    """

    def __init__(
        self,
        primary: LLMBackend,
        secondary: LLMBackend,
        *,
        label: str | None = None,
        retry_secondary_on: tuple[type[BaseException], ...] | None = None,
    ) -> None:
        self.primary = primary
        self.secondary = secondary
        self._label = label or "fallback"
        self._retry_secondary_on = retry_secondary_on
        self._counts: Counter[str] = Counter()
        self._last_used: str | None = None

    def _counts_view(self) -> Counter[str]:
        """Return a Counter mapping ``"primary" | "secondary"`` to call counts."""
        return self._counts

    def stats(self) -> dict[str, int]:
        """Snapshot of ``primary`` vs ``secondary`` invocations."""
        return {
            "primary": self._counts.get("primary", 0),
            "secondary": self._counts.get("secondary", 0),
            "errors_primary": self._counts.get("errors_primary", 0),
            "errors_secondary": self._counts.get("errors_secondary", 0),
        }

    def last_used(self) -> str | None:
        """Return the tag of the backend that served the most recent call."""
        return self._last_used

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        **kw: Any,
    ) -> LLMResponse:
        try:
            resp = self.primary.generate(prompt, system=system, json_mode=json_mode, **kw)
            self._counts["primary"] += 1
            self._last_used = "primary"
            return resp
        except BaseException as exc:  # noqa: BLE001  (intentional, narrowed below)
            if self._retry_secondary_on is not None and not isinstance(exc, self._retry_secondary_on):
                # Outside the allow-list; surface immediately, do not fall back.
                raise
            self._counts["errors_primary"] += 1
            _log.warning(
                "%s: primary backend raised %s: %s — falling back to secondary",
                self._label,
                type(exc).__name__,
                exc,
            )
            try:
                resp = self.secondary.generate(prompt, system=system, json_mode=json_mode, **kw)
            except BaseException as exc2:  # noqa: BLE001
                self._counts["errors_secondary"] += 1
                _log.error(
                    "%s: secondary backend also raised %s: %s",
                    self._label,
                    type(exc2).__name__,
                    exc2,
                )
                raise
            self._counts["secondary"] += 1
            self._last_used = "secondary"
            return resp
