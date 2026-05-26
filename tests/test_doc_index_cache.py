"""Tests for doc-index cache refactor."""
import pytest
from attrhc.rag.pipeline import CacheMode


def test_cache_mode_has_enabled_and_disabled():
    assert CacheMode.ENABLED == "enabled"
    assert CacheMode.DISABLED == "disabled"


def test_cache_mode_no_answer_modes():
    names = {m.name for m in CacheMode}
    assert "ANSWER_ALL" not in names
    assert "ANSWER_HINT" not in names
    assert "DOC_INDEX" not in names


def test_prompt_template_no_memory_section():
    from attrhc.rag.prompts import GEN_USER_TMPL
    assert "{memory_section}" not in GEN_USER_TMPL


def test_prompt_renders_without_memory_section():
    from attrhc.rag.prompts import GEN_USER_TMPL
    rendered = GEN_USER_TMPL.format(query="What year?", evidence="[0] doc text")
    assert "What year?" in rendered
    assert "[0] doc text" in rendered
