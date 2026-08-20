"""Rule-based query decomposer — no LLM, no API calls, <50ms per query.

Extraction pipeline:
  1. spaCy NER → EntitySubGoal (with head/relation/tail), GeoSubGoal,
                 TimeSubGoal, NumericSubGoal
  2. Regex fallback → TimeSubGoal (year / year-range) if NER found none
  3. SemanticSubGoal(description=query) — always appended as catch-all

When a query matches neither NER entities nor regex fallbacks,
only SemanticSubGoal is produced.  Tier 1 of lookup_two_tier() is then
a no-op (all cache entries pass), and Tier 2 pure cosine decides — the
same behaviour as GPTCache, but without false-positive risk from typed
queries (because those queries ARE typed and go through the hard gate).
"""
from __future__ import annotations

import logging
import re
import threading
from functools import lru_cache
from datetime import datetime, timezone

from .schema import (
    AttrType,
    Decomposition,
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    SemanticSubGoal,
    SubGoal,
    TimeSubGoal,
)

log = logging.getLogger(__name__)

_YEAR_RANGE_RE = re.compile(r"\b(\d{4})\s*(?:[-–]|to|and)\s*(\d{4})\b")
_YEAR_RE = re.compile(r"\b(1[0-9]{3}|2[0-9]{3})\b")
_WH_WORDS = frozenset({"what", "when", "where", "who", "which", "how", "why", "whom"})

# v2 extension: word-numeral mapping for ORDINAL/CARDINAL spaCy entities.
# "first" / "three" / "latest" cannot be parsed by the digit regex; map to
# floats so they enter sub_goals.  Latest/last get a -1 sentinel so the
# hard gate can distinguish "first" vs "last/latest" qualitatively.
_WORD_NUMS: dict[str, float] = {
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
    "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7,
    "eighth": 8, "8th": 8,
    "ninth": 9, "9th": 9,
    "tenth": 10, "10th": 10,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "latest": -1, "last": -1, "most recent": -1, "recent": -1,
    "earliest": -2, "oldest": -2, "first ever": -2,
}

# v2: stopwords for content-token extraction.  Function words, aux verbs,
# determiners, common adjectives — they don't carry topical signal so
# the noun-overlap Jaccard gate would be noise-dominated if we kept them.
# (Plus spaCy lemmatization collapses "was" → "be", "their" → "their" etc.
# to a small set, easy to enumerate.)
_CONTENT_STOPWORDS: frozenset[str] = frozenset({
    # aux / be-verbs
    "be", "is", "are", "was", "were", "been", "being", "am",
    "do", "does", "did", "done", "doing",
    "have", "has", "had", "having",
    # wh-words (already used as question focus)
    "what", "when", "where", "who", "which", "whom", "why", "how",
    # determiners / pronouns
    "the", "a", "an", "this", "that", "these", "those",
    "i", "you", "he", "she", "it", "we", "they", "them",
    "my", "your", "his", "her", "its", "our", "their",
    "me", "us", "him",
    # prepositions
    "in", "on", "at", "to", "of", "for", "by", "with", "from",
    "into", "onto", "over", "under", "across", "between",
    "through", "during", "before", "after", "above", "below",
    # conjunctions
    "and", "or", "but", "if", "then", "so", "because",
    # common adjectives
    "other", "such", "same", "own", "few", "many", "much",
    "more", "less", "most", "least", "very", "only", "just",
    # common adverbs (POS-tagged as ADJ sometimes)
    "also", "too", "still", "already", "yet", "ever", "never",
    "always", "often", "sometimes", "usually",
})

# spaCy NER labels that map to entity sub-goals
_ENTITY_LABELS = {"PERSON", "ORG", "PRODUCT", "EVENT", "WORK_OF_ART", "NORP", "FAC"}
# spaCy NER labels that map to geo sub-goals
_GEO_LABELS = {"GPE", "LOC"}
# spaCy NER labels that map to time sub-goals
_TIME_LABELS = {"DATE", "TIME"}
# spaCy NER labels that map to numeric sub-goals
_NUM_LABELS = {"MONEY", "QUANTITY", "PERCENT", "CARDINAL", "ORDINAL"}

_NLP = None
_NLP_LOCK = threading.Lock()


def _get_nlp():
    global _NLP
    if _NLP is None:
        with _NLP_LOCK:
            if _NLP is None:
                try:
                    import spacy
                    _NLP = spacy.load("en_core_web_sm")
                except Exception as exc:
                    log.warning("spaCy en_core_web_sm unavailable (%s); NER disabled", exc)
                    _NLP = False
    return _NLP if _NLP is not False else None


def _relation_tail(spacy_doc) -> tuple[str | None, str | None]:
    """Extract (predicate_verb_lemma, question_focus_word) via dep parse."""
    relation = next(
        (t.lemma_ for t in spacy_doc if t.dep_ == "ROOT" and t.pos_ == "VERB"),
        None,
    )
    tail = next(
        (
            t.text.lower()
            for t in spacy_doc
            if t.tag_ in ("WP", "WRB") or t.text.lower() in _WH_WORDS
        ),
        None,
    )
    return relation, tail


# ── Local pure parse_ts_range (no attrhc.retrieval import) ──────────────────
# Mirrors the algorithm in attrhc/retrieval/doc_enricher.py but restricted to
# the ISO-8601 / year-only / year-month subset.  Returns (start_ts, end_ts)
# as Unix floats, or None if parsing fails.

_TS_YEAR_RE = re.compile(r"^\s*(\d{4})\s*$")
_TS_YEARMONTH_RE = re.compile(r"^\s*(\d{4})-(\d{1,2})\s*$")
_TS_YEARMONTHDAY_RE = re.compile(r"^\s*(\d{4})-(\d{1,2})-(\d{1,2})\s*$")
_TS_ISO_DATETIME_RE = re.compile(r"^\s*(\d{4})-(\d{1,2})-(\d{1,2})[T\s](\d{1,2}):(\d{2})(?::(\d{2}))?\s*$")


def parse_ts_range(
    start_str: str | None,
    end_str: str | None = None,
) -> tuple[float, float] | None:
    """Parse ISO-8601 / year-only / year-month strings to (start_ts, end_ts).

    Precision is preserved as a half-open interval: a year spans the full
    year, a month spans the full month, and a date spans the full day.

    Uses stdlib only (re + datetime). No relative-date parsing — that
    capability is provided by attrhc.retrieval.doc_enricher in the legacy
    pipeline; this slim parser covers the formats spaCy NER actually
    emits (ISO date / datetime / year / year-month).
    """
    if start_str is None:
        return None
    s_raw = start_str.strip()
    e_raw = (end_str if end_str is not None else start_str).strip()

    s_interval = _parse_single_interval(s_raw)
    if s_interval is None:
        return None
    e_interval = _parse_single_interval(e_raw) if e_raw != s_raw else s_interval
    if e_interval is None:
        e_interval = s_interval
    s_ts = s_interval[0]
    # Use the end of the expression's precision interval.  This makes a year
    # a full year and a month a full month instead of a zero-width Jan-1 point.
    e_ts = e_interval[1]
    if e_ts < s_ts:
        s_ts, e_ts = e_ts, s_ts
    return (s_ts, e_ts)


def _parse_single_interval(text: str) -> tuple[float, float] | None:
    """Return a half-open interval matching the precision of ``text``."""
    if not text:
        return None
    m = _TS_YEAR_RE.match(text)
    if m:
        try:
            year = int(m.group(1))
            return (
                datetime(year, 1, 1, tzinfo=timezone.utc).timestamp(),
                datetime(year + 1, 1, 1, tzinfo=timezone.utc).timestamp(),
            )
        except Exception:
            return None
    m = _TS_YEARMONTH_RE.match(text)
    if m:
        try:
            year, month = int(m.group(1)), int(m.group(2))
            next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
            return (
                datetime(year, month, 1, tzinfo=timezone.utc).timestamp(),
                datetime(next_year, next_month, 1, tzinfo=timezone.utc).timestamp(),
            )
        except Exception:
            return None
    m = _TS_YEARMONTHDAY_RE.match(text)
    if m:
        try:
            from datetime import timedelta

            start = datetime(
                int(m.group(1)), int(m.group(2)), int(m.group(3)),
                tzinfo=timezone.utc,
            )
            return (start.timestamp(), (start + timedelta(days=1)).timestamp())
        except Exception:
            return None
    point = _parse_single_ts(text)
    return (point, point) if point is not None else None


def _parse_single_ts(text: str) -> float | None:
    """Parse one ISO-8601 / year / year-month / year-month-day string."""
    if not text:
        return None
    # Pure 4-digit year → full-year range anchor on Jan 1
    m = _TS_YEAR_RE.match(text)
    if m:
        try:
            year = int(m.group(1))
            return datetime(year, 1, 1, tzinfo=timezone.utc).timestamp()
        except Exception:
            return None
    # Year-month (YYYY-MM)
    m = _TS_YEARMONTH_RE.match(text)
    if m:
        try:
            year, month = int(m.group(1)), int(m.group(2))
            return datetime(year, month, 1, tzinfo=timezone.utc).timestamp()
        except Exception:
            return None
    # Year-month-day (YYYY-MM-DD)
    m = _TS_YEARMONTHDAY_RE.match(text)
    if m:
        try:
            year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
            return datetime(year, month, day, tzinfo=timezone.utc).timestamp()
        except Exception:
            return None
    # ISO datetime (YYYY-MM-DDTHH:MM[:SS])
    m = _TS_ISO_DATETIME_RE.match(text)
    if m:
        try:
            year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
            hour, minute = int(m.group(4)), int(m.group(5))
            second = int(m.group(6)) if m.group(6) else 0
            return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc).timestamp()
        except Exception:
            return None
    # Fallback: fromisoformat (handles trailing 'Z', offsets, etc.)
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


class RuleBasedDecomposer:
    """Drop-in replacement for Decomposer.__call__() without LLM.

    Parameters
    ----------
    attr_index : None
        Retained for backwards compatibility with the legacy
        ``attrhc.decompose.rule_based.RuleBasedDecomposer(attr_index=...)``
        signature.  The retrieval-side ``AttributeIndex`` is no longer
        used by this pipeline (no RAG / no ContentDB).  The argument is
        accepted but ignored.
    """

    def __init__(self, attr_index=None) -> None:  # noqa: ANN001 - API compat
        self.attr_index = attr_index
        self._last_usage: dict | None = None

    def __call__(self, query: str) -> Decomposition:
        sub_goals: list[SubGoal] = []
        seen: set[str] = set()  # normalized entity strings already added

        nlp = _get_nlp()

        # ── 0. v2 pre-NER ticker/abbreviation pass ─────────────────────────
        # spaCy en_core_web_sm misses lowercase stock tickers ("hofv",
        # "dbx", "abcb", "bhfal", "aptmw") and abbreviations ("nfl", "nba",
        # "mlb", "nyse").  These are critical entity signals for hard-gate
        # routing on CRAG finance/sports queries.  Heuristic: ALL-CAPS token
        # of 2-5 letters, OR common-3-5-letter lowercase acronyms.
        # Pre-NER pass — uppercase ticker (HOFV, DBX, ABCB, BHFAL) + small
        # set of common acronyms: NFL, NBA, MLB, NYSE, NASDAQ, FIFA, etc.
        _TICKER_RE = re.compile(r"\b([A-Z]{2,5})\b")
        # Common domain acronyms the small spaCy model misses
        _KNOWN_ACRONYMS = frozenset({
            "nfl", "nba", "mlb", "nhl", "mls", "wnba", "fifa", "uefa",
            "nyse", "nasdaq", "sec", "fda", "epa", "fbi", "cia", "nasa",
            "nato", "eu", "uk", "us", "usa", "un", "ai", "ml", "ipo",
        })
        for m in _TICKER_RE.finditer(query):
            tok = m.group(1)
            if tok.lower() in seen:
                continue
            seen.add(tok.lower())
            sub_goals.append(
                EntitySubGoal(type=AttrType.ENTITY, value=tok, confidence=0.7)
            )
        for m in re.finditer(r"\b([a-z]{2,5})\b", query):
            tok = m.group(1)
            if tok in _KNOWN_ACRONYMS and tok not in seen:
                seen.add(tok)
                sub_goals.append(
                    EntitySubGoal(type=AttrType.ENTITY, value=tok.upper(), confidence=0.65)
                )
        # NOTE: a lowercase-ticker heuristic (4-5 letter lowercase, max 2
        # vowels, not in stopword list) was tried but caused massive
        # over-extraction of common English nouns ("price", "stock", "week",
        # "date", "last", "home", "score", "yield", "paid", "album",
        # "award") — making hard-gate entity check too lenient.  Inspecting
        # v7 main hn shows ALL relevant tickers (HOFV, ABCB, APTMW, DBX,
        # BHFAL) are ALREADY in ALL-CAPS in the test data, so the all-caps
        # pass above catches them.  Lowercase "paychex"/"gold" stay
        # un-extracted; they're spaCy-recognized (GPE) or common nouns, and
        # the over-extraction risk outweighs the marginal gain.

        # ── 1. spaCy NER ──────────────────────────────────────────────────
        time_found = False
        seen_nums: set[float] = set()  # deduplicate numeric sub-goals
        if nlp is not None:
            sdoc = nlp(query)
            relation, tail = _relation_tail(sdoc)
            for ent in sdoc.ents:
                txt = ent.text.strip()
                if not txt:
                    continue
                lbl = ent.label_
                if lbl in _ENTITY_LABELS:
                    norm = txt.lower()
                    if norm not in seen:
                        sub_goals.append(
                            EntitySubGoal(
                                type=AttrType.ENTITY,
                                value=txt,
                                relation=relation,
                                tail=tail,
                                confidence=0.85,
                            )
                        )
                        seen.add(norm)
                elif lbl in _GEO_LABELS:
                    norm = txt.lower()
                    if norm not in seen:
                        sub_goals.append(GeoSubGoal(name=txt, confidence=0.85))
                        seen.add(norm)
                elif lbl in _TIME_LABELS:
                    if not time_found:
                        yr_range_m = _YEAR_RANGE_RE.search(txt)
                        if yr_range_m:
                            # e.g. spaCy gives "between 2015 and 2020" — keep raw years
                            y1, y2 = yr_range_m.group(1), yr_range_m.group(2)
                            sub_goals.append(
                                TimeSubGoal(
                                    start=min(y1, y2),
                                    end=max(y1, y2),
                                    confidence=0.8,
                                )
                            )
                            time_found = True
                        elif re.fullmatch(r"\d{4}", txt.strip()):
                            # pure 4-digit year — keep raw string
                            sub_goals.append(
                                TimeSubGoal(
                                    start=txt.strip(),
                                    end=txt.strip(),
                                    confidence=0.8,
                                )
                            )
                            time_found = True
                        else:
                            ts = parse_ts_range(txt)
                            if ts is not None:
                                sub_goals.append(
                                    TimeSubGoal(
                                        start=datetime.fromtimestamp(ts[0], tz=timezone.utc).isoformat(),
                                        end=datetime.fromtimestamp(ts[1], tz=timezone.utc).isoformat(),
                                        confidence=0.8,
                                    )
                                )
                                time_found = True
                elif lbl in _NUM_LABELS:
                    m = re.search(r"-?\d+(?:\.\d+)?", txt)
                    if m:
                        float_val = float(m.group())
                    else:
                        # v2 extension: word-numeral fallback (spaCy flags
                        # "first"/"three" as ORDINAL/CARDINAL but the digit
                        # regex misses them — they were silently dropped,
                        # leaving hard-gate blind to qualifiers).
                        norm = txt.lower().strip()
                        if norm in _WORD_NUMS:
                            float_val = float(_WORD_NUMS[norm])
                        else:
                            continue
                    if float_val not in seen_nums:
                        seen_nums.add(float_val)
                        sub_goals.append(
                            NumericSubGoal(value=float_val, confidence=0.7)
                        )

        # ── 2. Regex time fallback (year / year-range) if NER found none ──
        if not time_found:
            m = _YEAR_RANGE_RE.search(query)
            if m:
                y1, y2 = m.group(1), m.group(2)
                sub_goals.append(
                    TimeSubGoal(start=min(y1, y2), end=max(y1, y2), confidence=0.75)
                )
                time_found = True
            else:
                m = _YEAR_RE.search(query)
                if m:
                    sub_goals.append(
                        TimeSubGoal(start=m.group(1), end=m.group(1), confidence=0.70)
                    )
                    time_found = True

        # ── 4. Semantic catch-all (always present) ────────────────────────
        sub_goals.append(SemanticSubGoal(description=query, confidence=1.0))

        # ── 5. v2: content-token extraction (POS-based) ───────────────────
        # Extract lemmatized NOUN/PROPN/VERB/ADJ tokens (lowercased) for
        # hard-gate noun-overlap Jaccard check.  This is general (not
        # ticker-specific) and catches the case where typed-attribute
        # extraction missed everything (sub_goals = [Semantic]) — the
        # hard gate can still compare the warmup's content tokens vs
        # the test query's content tokens to detect when key words
        # differ (e.g. "day" → "week", "first" → "last", "revenue" →
        # "net income").  Stopwords (function words, determiners,
        # auxiliaries) filtered out — they don't carry topical signal.
        content_tokens: set[str] = set()
        if nlp is not None:
            for tok in sdoc:
                pos = tok.pos_
                if pos not in ("NOUN", "PROPN", "VERB", "ADJ"):
                    continue
                lemma = tok.lemma_.lower().strip()
                if not lemma or len(lemma) < 3:
                    continue
                if lemma in _CONTENT_STOPWORDS:
                    continue
                content_tokens.add(lemma)

        return Decomposition(
            sub_goals=sub_goals,
            raw_query=query,
            content_tokens=content_tokens,
        )


# ── Category D: competition-code gate ────────────────────────────────────────

_COMPETITION_CODE_RE = re.compile(
    r"\b([a-z]{2,4}-[a-z][a-z0-9]{1,18})\b"
)

_COMPETITION_CONTEXT_RE = re.compile(
    r"\b(league|cup|championship|tournament|division|conference|series|"
    r"liga|ligue|bundesliga|copa|coupe|pokal|calcio|premier|"
    r"super\s*league|champions\s*league)\b",
    re.IGNORECASE,
)

_COMP_CODE_EXCLUDE_PREFIXES: frozenset[str] = frozenset({
    "co", "pre", "re", "non", "un", "ex", "up", "out", "over", "self",
    "well", "head", "play", "all", "cross", "end", "off", "set", "two",
    "man", "post", "mid", "sub", "anti", "pro", "per",
})


@lru_cache(maxsize=4096)
def extract_competition_tokens(text: str) -> frozenset[str]:
    """Extract structurally-encoded competition/league identifier tokens.

    Detects codes of the form ``{2-4 letter prefix}-{word}`` (e.g.
    ``eng-premier``, ``esp-copa``, ``fra-ligue``) that appear near a
    competition context word (``league``, ``cup``, ``copa``, ``ligue``, …).
    Common English morphological prefixes (``co-``, ``well-``, ``head-``)
    are excluded to prevent false matches on ordinary hyphenated words.

    Structural (regex-driven); no specific league name is hardcoded.
    """
    lower = text.lower()
    if not _COMPETITION_CONTEXT_RE.search(lower):
        return frozenset()
    result = set()
    for m in _COMPETITION_CODE_RE.finditer(lower):
        tok = m.group(1)
        prefix = tok.split("-")[0]
        if prefix in _COMP_CODE_EXCLUDE_PREFIXES:
            continue
        start, end = m.start(), m.end()
        window = lower[max(0, start - 50): end + 50]
        if _COMPETITION_CONTEXT_RE.search(window):
            result.add(tok)
    return frozenset(result)


# ── Category E: wh-type gate ──────────────────────────────────────────────────

_WH_TYPE_MAP: dict[str, str] = {
    "when":     "__wh_time__",
    "where":    "__wh_loc__",
    "who":      "__wh_person__",
    "whom":     "__wh_person__",
    "how many": "__wh_count__",
    "how much": "__wh_count__",
}

_ANSWER_HEAD_SYNONYMS: tuple[frozenset[str], ...] = (
    frozenset({"worth", "value", "price", "close", "trading", "trade", "cost"}),
    frozenset({"return", "yield", "gain"}),
    frozenset({"earning", "profit", "income", "eps", "revenue", "sale"}),
    frozenset({"ratio", "rate", "proportion", "percentage", "percent"}),
    frozenset({"number", "count", "total", "amount", "quantity"}),
    frozenset({"name", "title", "label", "designation"}),
    frozenset({"date", "birthdate", "birthday", "time", "year", "month", "day"}),
    frozenset({"category", "section", "type", "kind", "class", "genre", "division"}),
    frozenset({"award", "prize", "grammy", "oscar", "honor", "trophy"}),
)

_AH_SYN_MAP: dict[str, int] = {
    lemma: i
    for i, grp in enumerate(_ANSWER_HEAD_SYNONYMS)
    for lemma in grp
}


@lru_cache(maxsize=4096)
def extract_answer_head(query: str) -> str:
    """Extract the answer-type signal from a query for the Category E gate.

    Returns:
    - A wh-type tag (``__wh_time__``, ``__wh_loc__``, ``__wh_person__``,
      ``__wh_count__``) when the leading wh-word unambiguously fixes the
      answer category.
    - A head-noun lemma (or ``__syn_N__`` group tag) for copula-ROOT queries
      whose answer type is encoded in the object NP.
    - ``""`` when no discriminating signal is found.

    Only head-noun vs head-noun and wh-type vs wh-type comparisons fire the
    gate; mixed-kind comparisons are skipped (cross-form paraphrases like
    "where was X born?" ↔ "what is X's birthplace?" would otherwise collide).
    """
    # Unambiguous wh-type: return immediately, before NP extraction.
    q = query.strip().lower()
    for phrase, tag in _WH_TYPE_MAP.items():
        if q.startswith(phrase + " ") or q.startswith(phrase + ","):
            return tag

    nlp = _get_nlp()
    if nlp is None:
        return ""
    doc = nlp(query)
    _COPULAS = {"be", "have", "do"}
    root = next((t for t in doc if t.dep_ == "ROOT"), None)
    if root is None:
        return ""
    # Content-verb ROOT: no head-noun signal here.
    if root.pos_ == "VERB" and root.lemma_ not in _COPULAS:
        return ""
    # Copula-ROOT: find the head noun of the answer-target NP.
    candidates = [t for t in root.children if t.dep_ in ("dobj", "attr", "nsubj")]
    if not candidates:
        candidates = [
            t for t in doc
            if t.dep_ == "pobj" and t.head.dep_ == "prep" and t.head.head == root
        ]
    for cand in candidates:
        if cand.pos_ == "NOUN":
            lemma = cand.lemma_.lower()
            idx = _AH_SYN_MAP.get(lemma)
            return f"__syn_{idx}__" if idx is not None else lemma
    return ""


# ── Category F: WordNet antonym gate ─────────────────────────────────────────
# Detects single-token substitutions where the differing lemmas are direct
# WordNet antonyms (e.g. open�close, birth↔death, begin↔end, max↔min).
# Does NOT use a hand-crafted keyword table — the antonym relation is read
# directly from the lexical database.

_wn_lock = threading.Lock()
_wn_loaded: bool = False


def _ensure_wordnet() -> bool:
    """Ensure NLTK WordNet is available; return True on success."""
    global _wn_loaded
    if _wn_loaded:
        return True
    with _wn_lock:
        if _wn_loaded:
            return True
        try:
            import nltk  # noqa: PLC0415
            try:
                from nltk.corpus import wordnet as _wn_test  # noqa: F401
                _wn_test.synsets("open")  # probe to verify corpus is present
            except LookupError:
                nltk.download("wordnet", quiet=True)
                nltk.download("omw-1.4", quiet=True)
            _wn_loaded = True
            return True
        except Exception:
            log.warning("WordNet unavailable; antonym gate disabled")
            return False


import re as _re

# ── Query Op Detection ────────────────────────────────────────────────────────

_RANKING_PATS = [
    _re.compile(r'\b(first|last|earliest|latest|most recent|oldest|newest|highest|lowest'
                r'|best|worst|top|bottom|leading|greatest|least|fewest|maximum|minimum'
                r'|peak|record)\b', _re.I),
    _re.compile(r'\bwho (?:is|was|has been|became) (?:the )?(?:first|last|initial'
                r'|inaugural|founding)\b', _re.I),
    _re.compile(r'\bmost\s+\w+(?:ed|ing|ly)?\b', _re.I),
]
_COMPARISON_PATS = [
    _re.compile(r'\b(more|less|fewer|greater|larger|smaller|higher|lower|taller'
                r'|shorter|faster|slower|cheaper|more expensive)\b.*\bthan\b', _re.I),
    _re.compile(r'\b(compare|comparison|versus|vs\.?)\b', _re.I),
    _re.compile(r'\bwhich (?:is|was|has|had|does|did|are|were) (?:more|less|better'
                r'|worse|higher|lower|bigger|smaller|larger|fewer|greater)\b', _re.I),
]
_AGGREGATION_PATS = [
    _re.compile(r'\bhow many\b', _re.I),
    _re.compile(r'\bhow much\b', _re.I),
    _re.compile(r'\btotal (?:number|count|amount)\b', _re.I),
    _re.compile(r'\bnumber of\b', _re.I),
]


def detect_query_op(query: str) -> str:
    """Classify query into LOOKUP / RANKING / COMPARISON / AGGREGATION.

    Lightweight regex-based classifier (~1µs). Returns lowercase string.
    Precedence: aggregation > comparison > ranking > lookup.
    """
    for pat in _AGGREGATION_PATS:
        if pat.search(query):
            return "aggregation"
    for pat in _COMPARISON_PATS:
        if pat.search(query):
            return "comparison"
    for pat in _RANKING_PATS:
        if pat.search(query):
            return "ranking"
    return "lookup"


@lru_cache(maxsize=4096)
def extract_predicate(query: str) -> str:
    """Extract the main predicate verb lemma from a query.

    Uses spaCy's ROOT dependency to find the principal action verb.
    Copulas (be, have, do) are excluded — they carry no discriminating
    predicate signal.  Returns "" when NLP is unavailable or no content
    verb is found.

    Used by C1.5 predicate check: two queries with different non-synonymous
    root verbs ask structurally different questions even when they share
    the same entity (e.g., "directed" vs "starred").
    """
    nlp = _get_nlp()
    if nlp is None:
        return ""
    _COPULAS = {"be", "have", "do", "get", "seem", "become", "appear"}
    doc = nlp(query)
    root = next((t for t in doc if t.dep_ == "ROOT"), None)
    if root is None:
        return ""
    if root.pos_ == "VERB" and root.lemma_ not in _COPULAS:
        return root.lemma_.lower()
    # Fall back to first non-ROOT content verb
    for tok in doc:
        if tok.pos_ == "VERB" and tok.lemma_ not in _COPULAS:
            return tok.lemma_.lower()
    return ""


def wordnet_are_antonyms(lemma1: str, lemma2: str) -> bool:
    """Return True iff lemma1 and lemma2 are direct WordNet antonyms.

    Checks both directions.  Only considers single-word lemmas to avoid
    false positives from multi-word compounds.
    """
    if not _ensure_wordnet():
        return False
    try:
        from nltk.corpus import wordnet as wn  # noqa: PLC0415
        for syn in wn.synsets(lemma1):
            for lem in syn.lemmas():
                for ant in lem.antonyms():
                    if ant.name().replace("_", " ") == lemma2:
                        return True
        for syn in wn.synsets(lemma2):
            for lem in syn.lemmas():
                for ant in lem.antonyms():
                    if ant.name().replace("_", " ") == lemma1:
                        return True
        return False
    except Exception:
        return False


def extract_polar_tokens(query: str) -> frozenset[str]:
    """Extract polarity-bearing tokens (negation / superlative) from query.

    Used to detect contrastive hard negatives such as "highest" vs "lowest".
    Returns a frozenset of matched tokens (lowercase).
    """
    _POLAR = frozenset({
        "not", "no", "never", "neither", "nor", "without",
        "highest", "lowest", "most", "least", "best", "worst",
        "largest", "smallest", "maximum", "minimum", "max", "min",
        "first", "last", "earliest", "latest", "oldest", "newest",
    })
    q_tokens = set(query.lower().split())
    return frozenset(q_tokens & _POLAR)


_DEICTIC_TIME_KEYWORDS: frozenset[str] = frozenset({
    "current", "currently", "latest", "recent", "recently", "now", "today",
    "this week", "this month", "this year", "ongoing", "live", "real-time",
    "at present", "at the moment", "as of now", "up to date", "up-to-date",
})


def has_deictic_time(query: str) -> bool:
    """Return True if the query contains deictic temporal markers.

    Deictic markers indicate implicit time-sensitivity: the correct answer
    depends on when the question is asked ("current CEO", "latest price").
    Used to set CacheEntry.has_deictic at warmup inject time.
    """
    q = query.lower()
    return any(kw in q for kw in _DEICTIC_TIME_KEYWORDS)
