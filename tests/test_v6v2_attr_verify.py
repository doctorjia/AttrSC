"""Tests for the post-hoc attribute verifier used in v6-v2 data gen."""
import sys
sys.path.insert(0, '/root/AttrSC')
from scripts.attr_verify import verify_attrs, extract_attrs_from_query, AttrBag, verify_excluded


def _bag(entity=(), time=(), numeric=(), geo=()):
    return AttrBag(entity=list(entity), time=list(time), numeric=list(numeric), geo=list(geo))


def test_extract_attrs_from_query_picks_up_entity():
    bag = extract_attrs_from_query("what was HOFV stock price yesterday?")
    assert "HOFV" in bag.entity


def test_extract_attrs_from_query_picks_up_numeric():
    bag = extract_attrs_from_query("what is the GDP of 21.5 trillion dollars?")
    assert any("21.5" in v for v in bag.numeric)


def test_extract_attrs_from_query_handles_empty():
    bag = extract_attrs_from_query("what is the meaning of life?")
    assert isinstance(bag, AttrBag)


def test_verify_attrs_all_present():
    src = _bag(entity=["HOFV"])
    new = _bag(entity=["HOFV"])
    passed, missing, extra = verify_attrs("q with HOFV ticker", src, new=new)
    assert passed is True
    assert missing == []


def test_verify_attrs_case_insensitive():
    src = _bag(entity=["HOFV"])
    # Decomposer may surface lowercase variant
    new = _bag(entity=["hofv"])
    passed, missing, _ = verify_attrs("q with hofv ticker", src, new=new)
    assert passed is True


def test_verify_attrs_missing_detected():
    src = _bag(entity=["HOFV", "DBX"])
    new = _bag(entity=["HOFV"])
    passed, missing, _ = verify_attrs("q with HOFV only", src, new=new)
    assert passed is False
    assert "DBX" in missing or "dbx" in [m.lower() for m in missing]


def test_verify_attrs_substring_match():
    """"HOFV" in src is satisfied by "HOFV" appearing in a longer entity
    like "HOFV Inc" surfaced by decomposer."""
    src = _bag(entity=["HOFV"])
    new = _bag(entity=["HOFV Inc"])
    passed, missing, _ = verify_attrs("HOFV Inc", src, new=new)
    assert passed is True


def test_verify_excluded_present():
    excluded = _bag(entity=["HOFV"])
    new = _bag(entity=["AAPL"])
    ok, violated = verify_excluded("q with AAPL", new=new, excluded_bag=excluded)
    assert ok is True
    assert violated == []


def test_verify_excluded_violated():
    excluded = _bag(entity=["HOFV"])
    new = _bag(entity=["HOFV", "AAPL"])
    ok, violated = verify_excluded("q with HOFV and AAPL", new=new, excluded_bag=excluded)
    assert ok is False
    assert any("HOFV" in v.upper() for v in violated)
