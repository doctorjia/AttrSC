"""Tests for CARA unified constraint framework."""
import math
import pytest
from attrhc.retrieval.fact_extractor import Fact


def _num_fact(**kw) -> Fact:
    defaults = dict(chunk_id="c1", entity="A", attribute_raw="x",
                    attribute="total_revenue", value=1_000_000.0,
                    unit="CNY", period="2024")
    defaults.update(kw)
    return Fact(**defaults)


def _cat_fact(**kw) -> Fact:
    defaults = dict(chunk_id="c1", entity="Doc1", attribute_raw="案由",
                    attribute="case_type", value=float("nan"),
                    unit="", period="", fact_type="categorical",
                    value_text="行政行为-行政登记")
    defaults.update(kw)
    return Fact(**defaults)


def test_numerical_fact_valid():
    assert _num_fact().is_valid()


def test_numerical_fact_nan_invalid():
    assert not _num_fact(value=float("nan")).is_valid()


def test_categorical_fact_valid():
    assert _cat_fact().is_valid()


def test_categorical_fact_empty_text_invalid():
    assert not _cat_fact(value_text="").is_valid()


def test_fact_default_fact_type_is_numerical():
    f = _num_fact()
    assert f.fact_type == "numerical"
    assert f.value_text == ""
