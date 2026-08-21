"""Tests for data/vCache_SBLAClean/clean_bad_bench.py."""
from pathlib import Path

import pytest

from data.vCache_SBLAClean.clean_bad_bench import load_bad_bench

REPO_ROOT = Path(__file__).resolve().parent.parent
EXCEL_PATH = REPO_ROOT / "docs" / "bad_bench_data.xlsx"


def test_load_bad_bench_returns_dict_indexed_by_id():
    bad = load_bad_bench(EXCEL_PATH)
    assert isinstance(bad, dict)
    assert len(bad) == 2481  # total high+medium in Bad_Bench_Data sheet


def test_load_bad_bench_excludes_low_severity():
    """Excel contains a '低严重度_L1_L9' sheet; we only read Bad_Bench_Data (高+中)."""
    bad = load_bad_bench(EXCEL_PATH)
    severities = {entry["severity"] for entry in bad.values()}
    assert "低" not in severities


def test_load_bad_bench_required_fields_per_entry():
    bad = load_bad_bench(EXCEL_PATH)
    sample = next(iter(bad.values()))
    assert set(sample.keys()) == {"class_id", "category", "severity", "prompt_before"}
    assert sample["severity"] in {"高", "中"}


def test_load_bad_bench_known_id():
    """ID 730 is a known C_Meta row from docs."""
    bad = load_bad_bench(EXCEL_PATH)
    assert 730 in bad
    assert bad[730]["category"] == "C_Meta前缀污染"
    assert bad[730]["severity"] == "高"
    assert bad[730]["prompt_before"].startswith("Here is a semantically similar variation")
