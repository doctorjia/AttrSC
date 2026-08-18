"""Tests for ``attrsc.llm.fallback.FallbackLLM``.

Covers the contract:

* primary success → return primary's response, never invoke secondary.
* primary raises → fall back to secondary, return secondary's response.
* secondary also raises → propagate the secondary error, do not swallow.
* ``retry_secondary_on`` allow-list gates fallback on exception type.
* ``stats()`` and ``last_used()`` reflect the call distribution.
"""

from __future__ import annotations

import pytest

from attrsc.llm.base import LLMBackend, LLMResponse
from attrsc.llm.fallback import FallbackLLM


class _ScriptedBackend(LLMBackend):
    """Backend that returns canned replies or raises canned errors per prompt.

    The ``prompts_seen`` list lets the test assert which backend handled a
    request without resorting to mocks.
    """

    def __init__(self, label: str, script: list):
        self.label = label
        self.script = script  # list[LLMResponse | Exception]
        self.prompts_seen: list[str] = []

    def generate(self, prompt, *, system=None, json_mode=False, **kw) -> LLMResponse:
        self.prompts_seen.append(prompt)
        if not self.script:
            raise RuntimeError(f"script exhausted on backend {self.label}")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_primary_success_does_not_call_secondary():
    primary = _ScriptedBackend(
        "p",
        [LLMResponse(text="from-primary")],
    )
    secondary = _ScriptedBackend("s", [])
    fb = FallbackLLM(primary, secondary)

    resp = fb.generate("hello")

    assert resp.text == "from-primary"
    assert fb.last_used() == "primary"
    assert primary.prompts_seen == ["hello"]
    assert secondary.prompts_seen == []
    assert fb.stats() == {
        "primary": 1,
        "secondary": 0,
        "errors_primary": 0,
        "errors_secondary": 0,
    }


def test_primary_error_falls_back_to_secondary():
    primary = _ScriptedBackend(
        "p",
        [RuntimeError("primary down")],
    )
    secondary = _ScriptedBackend(
        "s",
        [LLMResponse(text="from-secondary")],
    )
    fb = FallbackLLM(primary, secondary)

    resp = fb.generate("hello")

    assert resp.text == "from-secondary"
    assert fb.last_used() == "secondary"
    assert primary.prompts_seen == ["hello"]
    assert secondary.prompts_seen == ["hello"]
    assert fb.stats() == {
        "primary": 0,
        "secondary": 1,
        "errors_primary": 1,
        "errors_secondary": 0,
    }


def test_secondary_error_propagates():
    primary_err = RuntimeError("primary down")
    secondary_err = RuntimeError("secondary down too")
    primary = _ScriptedBackend("p", [primary_err])
    secondary = _ScriptedBackend("s", [secondary_err])
    fb = FallbackLLM(primary, secondary)

    with pytest.raises(RuntimeError, match="secondary down too"):
        fb.generate("hello")

    assert fb.stats()["errors_secondary"] == 1
    assert fb.stats()["secondary"] == 0


def test_retry_secondary_on_allowlist_blocks_fallback_on_disallowed_error():
    class NotAllowedError(Exception):
        pass

    # Disallowed → must propagate, secondary must NOT be invoked.
    primary = _ScriptedBackend(
        "p",
        [NotAllowedError("ignored by allow-list")],
    )
    secondary = _ScriptedBackend("s", [])
    fb = FallbackLLM(
        primary,
        secondary,
        retry_secondary_on=(RuntimeError,),
    )

    with pytest.raises(NotAllowedError):
        fb.generate("hello")
    assert secondary.prompts_seen == []


def test_retry_secondary_on_allowlist_allows_listed_error():
    primary = _ScriptedBackend(
        "p",
        [RuntimeError("primary down")],
    )
    secondary = _ScriptedBackend(
        "s",
        [LLMResponse(text="from-secondary")],
    )
    fb = FallbackLLM(
        primary,
        secondary,
        retry_secondary_on=(RuntimeError,),
    )

    resp = fb.generate("hello")
    assert resp.text == "from-secondary"
    assert secondary.prompts_seen == ["hello"]


def test_chat_paths_route_through_generate_via_chat_default():
    """FallbackLLM inherits chat()→generate() from LLMBackend; verify it works."""
    primary = _ScriptedBackend(
        "p",
        [LLMResponse(text="from-primary")],
    )
    secondary = _ScriptedBackend(
        "s",
        [LLMResponse(text="from-secondary")],
    )
    fb = FallbackLLM(primary, secondary)

    # primary ok
    r = fb.chat([{"role": "user", "content": "Q1"}])
    assert r.text == "from-primary"

    # primary raises → secondary
    fb.chat([{"role": "user", "content": "Q2"}])
    assert fb.last_used() == "secondary"


def test_build_llm_dispatches_fallback_via_recursive_cfg():
    """Verify ``build_llm(backend='fallback')`` wires primary+secondary."""
    from types import SimpleNamespace

    from attrsc.llm import build_llm

    # Use deterministic stubs (HashEchoLLM) so we don't need a real Ollama.
    primary_cfg = SimpleNamespace(backend="hash_echo")
    secondary_cfg = SimpleNamespace(backend="hash_echo")
    cfg = SimpleNamespace(
        backend="fallback",
        label="test_dual",
        primary=primary_cfg,
        secondary=secondary_cfg,
        retry_secondary_on=None,
    )

    llm = build_llm(cfg)
    assert isinstance(llm, FallbackLLM)
    assert llm._label == "test_dual"
    # Both backends produce the same hash-echo output, so the call succeeds
    # via primary without falling back.
    out = llm.generate("hi")
    assert out.text
    assert llm.last_used() == "primary"


def test_build_llm_fallback_requires_both_sides():
    from types import SimpleNamespace

    from attrsc.llm import build_llm

    cfg = SimpleNamespace(backend="fallback", primary=None, secondary=None)
    with pytest.raises(ValueError, match="cfg.primary and cfg.secondary"):
        build_llm(cfg)
