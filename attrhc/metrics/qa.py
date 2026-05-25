"""Standard QA metrics: EM and F1 (SQuAD-style normalization)."""

from __future__ import annotations

import re
import string
from collections import Counter


_ARTICLES = {"a", "an", "the"}


def normalize_answer(s: str | int | float) -> str:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\s+", " ", s).strip()
    s = " ".join(w for w in s.split() if w not in _ARTICLES)
    return s


def exact_match(pred: str, gold: str | list[str]) -> float:
    p = normalize_answer(pred)
    if isinstance(gold, list):
        return float(any(normalize_answer(g) == p for g in gold))
    return float(normalize_answer(gold) == p)


def f1_score(pred: str, gold: str | list[str]) -> float:
    if isinstance(gold, list):
        return max((f1_score(pred, g) for g in gold), default=0.0)
    p = normalize_answer(pred).split()
    g = normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    pr = same / len(p)
    rc = same / len(g)
    return 2 * pr * rc / (pr + rc)


def char_f1_score(pred: str, gold: str | list[str]) -> float:
    """Character-level F1 for Chinese/mixed text (no tokenizer needed).

    Strips whitespace and ASCII punctuation, then computes F1 over the
    multiset of characters.  Works for both Chinese and English answers.
    """
    if isinstance(gold, list):
        return max((char_f1_score(pred, g) for g in gold), default=0.0)
    p_chars = list(re.sub(r"[\s\W]+", "", pred.lower()))
    g_chars = list(re.sub(r"[\s\W]+", "", gold.lower()))
    if not p_chars or not g_chars:
        return float(p_chars == g_chars)
    common = Counter(p_chars) & Counter(g_chars)
    same = sum(common.values())
    if same == 0:
        return 0.0
    pr = same / len(p_chars)
    rc = same / len(g_chars)
    return 2 * pr * rc / (pr + rc)
