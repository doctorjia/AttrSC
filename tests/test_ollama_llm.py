"""Tests for ``attrsc.llm.ollama.OllamaLLM``.

The real Ollama daemon is not contacted: ``openai.OpenAI`` is monkey-patched
with a fake that records the kwargs and returns canned chat-completion
responses, mirroring the deterministic offline style used elsewhere.
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from attrsc.llm.base import LLMResponse
from attrsc.llm.ollama import OllamaLLM


class _FakeChatCompletionsAPI:
    def __init__(self, content: str = "fake-llm-output") -> None:
        self.content = content
        self.last_kwargs: dict | None = None

    def create(self, **kw):
        self.last_kwargs = kw
        msg = SimpleNamespace(content=self.content)
        choice = SimpleNamespace(message=msg)
        usage = SimpleNamespace(prompt_tokens=11, completion_tokens=22, total_tokens=33)
        return SimpleNamespace(choices=[choice], usage=usage)


class _FakeClient:
    def __init__(self, content: str = "fake-llm-output") -> None:
        self.chat = SimpleNamespace(completions=_FakeChatCompletionsAPI(content))


@pytest.fixture
def fake_openai(monkeypatch):
    fake = _FakeClient(content="hello-from-ollama")

    def factory(*args, **kw):
        return fake

    mod_openai = importlib.import_module("openai")
    monkeypatch.setattr(mod_openai, "OpenAI", factory)
    return fake


def test_generate_falls_back_to_reasoning_field_when_content_empty():
    """Thinking / reasoning models leave ``content`` empty and put the
    actual answer in ``message.reasoning``.  OllamaLLM should surface it.
    """
    fake = _FakeClient(content="")
    msg = SimpleNamespace(content="", reasoning="42 is the answer")
    choice = SimpleNamespace(message=msg)
    usage = SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=3)
    canned = SimpleNamespace(choices=[choice], usage=usage)

    # Replace the existing create() method on the fake client's completions
    # API with one that returns our reasoning-only canned response.
    def make_resp(**kw):
        fake.chat.completions.last_kwargs = kw
        return canned

    fake.chat.completions.create = make_resp  # type: ignore[attr-defined]

    def factory(*args, **kw):
        return fake

    mod_openai = importlib.import_module("openai")
    mod_openai.OpenAI = factory

    llm = OllamaLLM(model_id="qwen3.5:9b")
    out = llm.generate("What is 6*7?")
    assert out.text == "42 is the answer"


def test_generate_falls_back_to_reasoning_content_alias():
    """OpenAI-style servers sometimes use ``reasoning_content`` instead."""

    class _Completions:
        def __init__(self):
            self.last_kwargs: dict | None = None

        def create(self, **kw):
            self.last_kwargs = kw
            msg = SimpleNamespace(content="", reasoning_content="alias-reasoning")
            choice = SimpleNamespace(message=msg)
            usage = SimpleNamespace(
                prompt_tokens=1, completion_tokens=2, total_tokens=3
            )
            return SimpleNamespace(choices=[choice], usage=usage)

    alias_client = SimpleNamespace(
        chat=SimpleNamespace(completions=_Completions())
    )

    def alias_factory(*args, **kw):
        return alias_client

    mod_openai = importlib.import_module("openai")
    mod_openai.OpenAI = alias_factory

    llm = OllamaLLM(model_id="qwen3.5:9b")
    out = llm.generate("hi")
    assert out.text == "alias-reasoning"


def test_generate_returns_llmresponse(fake_openai):
    llm = OllamaLLM(model_id="qwen3.5:9b", base_url="http://localhost:11434/v1")
    resp = llm.generate("What is the capital of France?")
    assert isinstance(resp, LLMResponse)
    assert resp.text == "hello-from-ollama"
    assert resp.usage == {
        "prompt_tokens": 11,
        "completion_tokens": 22,
        "total_tokens": 33,
    }


def test_generate_passes_system_prompt(fake_openai):
    llm = OllamaLLM(model_id="qwen3.5:9b")
    llm.generate("user msg", system="be terse")
    api = fake_openai.chat.completions
    sent_messages = api.last_kwargs["messages"]
    assert sent_messages[0] == {"role": "system", "content": "be terse"}
    assert sent_messages[1] == {"role": "user", "content": "user msg"}


def test_generate_json_mode_sets_response_format(fake_openai):
    llm = OllamaLLM(model_id="qwen3.5:9b")
    llm.generate("emit JSON", json_mode=True)
    kw = fake_openai.chat.completions.last_kwargs
    assert kw.get("response_format") == {"type": "json_object"}


def test_generate_uses_model_id_and_temperature(fake_openai):
    llm = OllamaLLM(model_id="qwen3.5:9b", temperature=0.42, max_new_tokens=256)
    llm.generate("hi")
    kw = fake_openai.chat.completions.last_kwargs
    assert kw["model"] == "qwen3.5:9b"
    assert kw["temperature"] == 0.42
    assert kw["max_tokens"] == 256


def test_generate_no_system_no_system_message(fake_openai):
    llm = OllamaLLM(model_id="qwen3.5:9b")
    llm.generate("hello")
    msgs = fake_openai.chat.completions.last_kwargs["messages"]
    # exactly one user message, no system
    assert len(msgs) == 1
    assert msgs[0]["role"] == "user"


def test_chat_flattens_messages(fake_openai):
    llm = OllamaLLM(model_id="qwen3.5:9b")
    llm.chat(
        [
            {"role": "system", "content": "you are helpful"},
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
        ]
    )
    msgs = fake_openai.chat.completions.last_kwargs["messages"]
    # chat() in LLMBackend drops the assistant turn and concatenates
    # remaining user/system content into a single user message.
    assert msgs[0] == {"role": "system", "content": "you are helpful"}
    assert msgs[1]["role"] == "user"
    assert "Q1" in msgs[1]["content"]
    assert "Q2" in msgs[1]["content"]


def test_api_key_env_resolves_via_env(monkeypatch, fake_openai):
    monkeypatch.setenv("MY_OLLAMA_TOKEN", "secret-token-value")
    captured: dict = {}

    def capturing_factory(*args, **kw):
        captured.update(kw)
        return fake_openai

    mod_openai = importlib.import_module("openai")
    monkeypatch.setattr(mod_openai, "OpenAI", capturing_factory)

    llm = OllamaLLM(model_id="qwen3.5:9b", api_key_env="MY_OLLAMA_TOKEN")
    # Pass base_url explicitly so the test is independent of OLLAMA_HOST in
    # the surrounding shell.
    llm.generate("hi")
    assert captured["api_key"] == "secret-token-value"


def test_base_url_defaults_to_localhost_11434_when_no_env(monkeypatch, fake_openai):
    """Without OLLAMA_HOST, default is the upstream localhost:11434."""
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    captured: dict = {}

    def capturing_factory(*args, **kw):
        captured.update(kw)
        return fake_openai

    mod_openai = importlib.import_module("openai")
    monkeypatch.setattr(mod_openai, "OpenAI", capturing_factory)

    llm = OllamaLLM(model_id="qwen3.5:9b")
    llm.generate("hi")
    assert captured["base_url"] == "http://localhost:11434/v1"


def test_base_url_uses_ollama_host_env_when_set(monkeypatch, fake_openai):
    """Honours OLLAMA_HOST so the project works on non-default ports."""
    monkeypatch.setenv("OLLAMA_HOST", "http://0.0.0.0:6388")
    captured: dict = {}

    def capturing_factory(*args, **kw):
        captured.update(kw)
        return fake_openai

    mod_openai = importlib.import_module("openai")
    monkeypatch.setattr(mod_openai, "OpenAI", capturing_factory)

    llm = OllamaLLM(model_id="qwen3.5:9b")
    llm.generate("hi")
    assert captured["base_url"] == "http://0.0.0.0:6388/v1"


def test_base_url_ollama_host_without_scheme_gets_http_prefix(monkeypatch, fake_openai):
    """Accepts ``OLLAMA_HOST=host:port`` without scheme and prefixes http://."""
    monkeypatch.setenv("OLLAMA_HOST", "my-host.example:6388")
    captured: dict = {}

    def capturing_factory(*args, **kw):
        captured.update(kw)
        return fake_openai

    mod_openai = importlib.import_module("openai")
    monkeypatch.setattr(mod_openai, "OpenAI", capturing_factory)

    llm = OllamaLLM(model_id="qwen3.5:9b")
    llm.generate("hi")
    assert captured["base_url"] == "http://my-host.example:6388/v1"


def test_api_key_fallback_when_env_unset(monkeypatch, fake_openai):
    monkeypatch.delenv("MY_OLLAMA_TOKEN", raising=False)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    captured: dict = {}

    def capturing_factory(*args, **kw):
        captured.update(kw)
        return fake_openai

    mod_openai = importlib.import_module("openai")
    monkeypatch.setattr(mod_openai, "OpenAI", capturing_factory)

    llm = OllamaLLM(model_id="qwen3.5:9b", api_key_env="MY_OLLAMA_TOKEN")
    llm.generate("hi")
    # Ollama ignores the value but OpenAI client rejects empty strings;
    # we always hand back "ollama" as the placeholder.
    assert captured["api_key"] == "ollama"


def test_base_url_trailing_slash_normalised(fake_openai):
    captured: dict = {}

    def capturing_factory(*args, **kw):
        captured.update(kw)
        return fake_openai

    mod_openai = importlib.import_module("openai")
    importlib.reload(mod_openai)
    mod_openai.OpenAI = capturing_factory
    # Re-import the ollama module to ensure fresh globals? Not strictly
    # needed since OllamaLLM looks up openai at call time inside _get_client.
    llm = OllamaLLM(
        model_id="qwen3.5:9b",
        base_url="http://localhost:11434/v1/",
    )
    llm.generate("hi")
    assert captured["base_url"] == "http://localhost:11434/v1"
