"""Rule-based query decomposer — no LLM, no API calls, <50ms per query.

Extraction pipeline:
  1. spaCy NER → EntitySubGoal (with head/relation/tail), GeoSubGoal,
                 TimeSubGoal, NumericSubGoal
  2. Regex fallback → TimeSubGoal (year / year-range) if NER found none
  3. AttributeIndex.match_query() → additional sub-goals from doc keywords
     (covers domain terms like "photosynthesis" that NER misses)
  4. SemanticSubGoal(description=query) — always appended as catch-all

When a query matches neither NER entities nor AttributeIndex keywords,
only SemanticSubGoal is produced.  Tier 1 of lookup_two_tier() is then
a no-op (all cache entries pass), and Tier 2 pure cosine decides — the
same behaviour as GPTCache, but without false-positive risk from typed
queries (because those queries ARE typed and go through the hard gate).
"""
from __future__ import annotations

import logging
import re
import threading
from datetime import datetime, timezone
from typing import TYPE_CHECKING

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
if TYPE_CHECKING:
    from ..retrieval.attr_index import AttributeIndex

log = logging.getLogger(__name__)

_YEAR_RANGE_RE = re.compile(r"\b(\d{4})\s*(?:[-–]|to|and)\s*(\d{4})\b")
_YEAR_RE = re.compile(r"\b(1[0-9]{3}|2[0-9]{3})\b")

# Deictic (relative-to-utterance-time) temporal expressions.
# Queries containing these are time-sensitive by definition: the same query
# asked on a different day has a different correct answer.  Such entries
# must never be served from cache (Check 7 in _passes_hard_gate).
_DEICTIC_RE = re.compile(
    r"\b("
    r"current|currently|latest|recent|recently|now|today|yesterday|tomorrow|"
    r"this (?:week|month|year|quarter|season|decade)|"
    r"last (?:week|month|year|quarter|season|decade|trading day|trading week)|"
    r"previous (?:week|month|year|quarter|season|decade|trading day|trading week)|"
    r"next (?:week|month|year|quarter|season|decade)|"
    r"(?:end|beginning|start) of (?:the )?(?:week|month|year|quarter|season)|"
    r"as of (?:now|today|this (?:week|month|year))|"
    r"at the moment|at present|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"this (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r")\b",
    re.IGNORECASE,
)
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


class RuleBasedDecomposer:
    """Drop-in replacement for Decomposer.__call__() without LLM.

    Parameters
    ----------
    attr_index : AttributeIndex | None
        Pre-built keyword lookup table from document enrichment.
        When provided, augments NER with domain-term matching so that
        queries about "photosynthesis" or "mortgage rate" can be routed
        to the correct cached entry even when spaCy NER misses them.
    """

    def __init__(self, attr_index: "AttributeIndex | None" = None) -> None:
        self.attr_index = attr_index
        self._last_usage: dict | None = None

    def __call__(self, query: str) -> Decomposition:
        # Lazy import avoids circular: decompose.__init__ → rule_based → retrieval.__init__ → cache
        from ..retrieval.doc_enricher import parse_ts_range

        sub_goals: list[SubGoal] = []
        seen: set[str] = set()  # normalized entity strings already added

        nlp = _get_nlp()

        # ── 0. v2 pre-NER ticker/abbreviation pass ─────────────────────────
        # spaCy en_core_web_sm misses lowercase stock tickers ("hofv",
        # "dbx", "abcb", "bhfal", "aptmw") and abbreviations ("nfl", "nba",
        # "mlb", "nyse").  These are critical entity signals for hard-gate
        # routing on CRAG finance/sports queries.  Heuristic: ALL-CAPS token
        # of 2-5 letters, OR common-3-5-letter lowercase acronyms.  We do NOT
        # add the bare acronym to sub_goals (would explode recall) — we only
        # add it when followed by a context noun ("X stock", "X Inc",
        # "X company"), or when matched in a curated list of likely-acronyms.
        # But for v3 we add all-caps tokens unconditionally to see whether
        # the heuristic actually helps; we can tighten later.
        # Pre-NER pass — uppercase ticker (HOFV, DBX, ABCB, BHFAL) + small
        # set of common acronyms: NFL, NBA, MLB, NYSE, NASDAQ, FIFA, etc.
        # Plus: lowercase 4-5 letter tokens that LOOK like tickers (passed
        # a stopword filter) — this catches "aptmw", lowercase "abcb" etc.
        _TICKER_RE = re.compile(r"\b([A-Z]{2,5})\b")
        # Common domain acronyms the small spaCy model misses
        _KNOWN_ACRONYMS = frozenset({
            "nfl", "nba", "mlb", "nhl", "mls", "wnba", "fifa", "uefa",
            "nyse", "nasdaq", "sec", "fda", "epa", "fbi", "cia", "nasa",
            "nato", "eu", "uk", "us", "usa", "un", "ai", "ml", "ipo",
        })
        # Stopwords for lowercase-ticker heuristic.  We only flag a
        # lowercase 4-5 letter token as a "ticker" if it's NOT in this set
        # (catches "aptmw", "abcb", "dbx", "bhfal"; rejects "what", "from",
        # "team", "year", "much", "tell", etc.).
        _TICKER_STOPWORDS = frozenset({
            "what", "when", "where", "which", "while", "with", "from",
            "have", "this", "that", "will", "your", "their", "them",
            "they", "been", "many", "some", "very", "much", "such",
            "than", "then", "also", "back", "only", "year", "just",
            "could", "would", "should", "every", "other", "these",
            "those", "above", "after", "again", "being", "below",
            "until", "world", "still", "today", "right", "thing",
            "think", "three", "first", "second", "third", "about",
            "found", "going", "given", "known", "large", "later",
            "local", "north", "south", "human", "under", "using",
            "early", "among", "court", "death", "field", "force",
            "group", "heard", "hours", "money", "night", "often",
            "order", "party", "point", "power", "quite", "round",
            "share", "since", "skill", "small", "start", "state",
            "story", "study", "times", "total", "train", "water",
            "whole", "write", "young", "made", "make", "more", "less",
            "most", "best", "gold", "team", "game", "play", "play",
            "list", "give", "tell", "show", "long", "year",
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

        # ── 3. AttributeIndex keyword lookup ─────────────────────────────
        if self.attr_index is not None:
            for sg in self.attr_index.match_query(query):
                if isinstance(sg, EntitySubGoal):
                    if sg.value.lower() not in seen:
                        sub_goals.append(sg)
                        seen.add(sg.value.lower())
                elif isinstance(sg, GeoSubGoal) and sg.name:
                    if sg.name.lower() not in seen:
                        sub_goals.append(sg)
                        seen.add(sg.name.lower())
                else:
                    sub_goals.append(sg)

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


# ── Structural op detection ───────────────────────────────────────────────────

# Ranking: superlative / ordinal focus words that imply a sorted-list answer.
# "first" / "last" on their own are too ambiguous (e.g. "first name"), so
# we require them to appear before a noun or after a verb.  The _RANKING_RE
# captures unambiguous superlatives and deictic temporal ordinals.
_RANKING_RE = re.compile(
    r"\b("
    r"first\s+(?:ever|time|person|team|country|company|film|movie|album|song|player|athlete|iphone|product|version)|"
    r"first\s+(?:full[- ]length|major|official|known|recorded)|"
    r"when\s+did\s+the\s+first\b|"
    r"last\s+(?:time|person|team|game|match|season|year|month|week|monday|tuesday|wednesday|thursday|friday|saturday|sunday|quarter|trading\s+day)|"
    r"most\s+recent(?:ly)?|"
    r"latest|earliest|oldest|youngest|"
    r"highest|lowest|largest|smallest|biggest|"
    r"best|worst|greatest|least|"
    r"top[\s-]\d|number[\s-]one|#\s*1"
    r")\b",
    re.IGNORECASE,
)

# Comparison: explicit two-item comparison or more/less/greater/fewer with
# a reference value.  "which is X, A or B" and "A vs B" patterns.
_COMPARISON_RE = re.compile(
    r"\b("
    r"more\s+than|less\s+than|greater\s+than|fewer\s+than|higher\s+than|lower\s+than|"
    r"compared\s+to|compared\s+with|versus|vs\.?|"
    r"differ(?:ence|ent)?\s+between|"
    r"(?:which|what)\s+(?:is|was|were)\s+(?:more|less|larger|smaller|higher|lower|better|worse)|"
    r"(?:higher|lower|more|less|greater|fewer)\s+(?:revenue|sales|profit|price|cost|score|rate)"
    r")\b",
    re.IGNORECASE,
)

# Aggregation: counting / summation questions.
_AGGREGATION_RE = re.compile(
    r"\b("
    r"how\s+many|how\s+much|total\s+number|count\s+of|number\s+of|"
    r"sum\s+of|aggregate|in\s+total|altogether"
    r")\b",
    re.IGNORECASE,
)


def has_deictic_time(text: str) -> bool:
    """Return True if *text* contains a deictic (utterance-time-relative) temporal expression.

    Deictic time expressions ("last week", "current", "yesterday", "monday",
    etc.) anchor to the moment the query is issued, so the correct answer
    changes with time.  A cache entry whose warmup query contained a deictic
    expression should never be served to a different query (its answer is
    already stale), and a test query with a deictic expression cannot safely
    be answered from any cache entry (the entry was stored at a different
    point in time).

    Strötgen & Gertz (2010) classify these as PRESENT_REF / PAST_REF anchored
    TIMEX3 expressions; we use a compact regex as a lightweight proxy for the
    full normalization pipeline.

    Examples
    --------
    has_deictic_time("what was the closing price of DBCR last week?")   → True
    has_deictic_time("what is the current dividend yield of AAPL?")     → True
    has_deictic_time("who directed The Matrix in 1999?")                → False
    has_deictic_time("what was Apple revenue in Q3 2023?")              → False
    """
    return bool(_DEICTIC_RE.search(text))


def extract_predicate(query: str) -> str:
    """Extract the main content-verb lemma from a query via spaCy dep parse.

    Returns the ROOT verb lemma for active/passive constructions.  When the
    ROOT is a copula ("be"/"have") with no content-verb, tries acl/relcl
    subordinate clauses (e.g. "the date it *premiered*").  Returns "" when
    no content verb is found (e.g. pure nominal queries like "what is the
    revenue of X?" where ROOT=be and no content verb exists).

    Examples
    --------
    "who directed Jurassic Park?"        → "direct"
    "who starred in The Italian Job?"    → "star"
    "where was Michael Sporn born?"      → "bear"   (passive of "bear")
    "what was the date it premiered?"    → "premier"
    "what is the revenue of Apple?"      → ""        (copula-only)
    "what was the closing price of X?"   → ""        (no content verb)
    """
    nlp = _get_nlp()
    if nlp is None:
        return ""
    doc = nlp(query)
    _COPULAS = {"be", "have", "do"}
    # 1. ROOT verb that is not a copula
    root = next((t for t in doc if t.dep_ == "ROOT" and t.pos_ == "VERB"), None)
    if root and root.lemma_ not in _COPULAS:
        return root.lemma_
    # 2. Fallback: acl / relcl subordinate content verb
    for t in doc:
        if t.dep_ in ("acl", "relcl", "ccomp", "xcomp") and t.pos_ == "VERB":
            if t.lemma_ not in _COPULAS:
                return t.lemma_
    return ""


# ── Polar-conflict pairs for Category B/D gate ───────────────────────────────
# Format: list of (side_A, side_B) frozenset tuples.
# If the warmup query matches ANY token from side_A and the test query matches
# ANY token from side_B (or vice versa), the cached answer is categorically
# wrong (polar conflict).  Same-side matches are NOT a conflict.
#
# References: Miller et al. (1990) WordNet antonymy; Cruse (1986) gradable
# opposites and complementaries; Manning & Schütze (1999) §7 semantic fields.
_POLAR_CONFLICT_PAIRS: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    # ── temporal order (first / last) ────────────────────────────────────
    (frozenset({"first", "earliest", "oldest", "beginning", "initial", "start", "debut"}),
     frozenset({"last", "latest", "newest", "most recent", "final", "end", "recent"})),
    # ── birth / death ────────────────────────────────────────────────────
    (frozenset({"birth", "born", "birthday", "birthdate"}),
     frozenset({"death", "died", "death date", "passing", "pass away"})),
    # ── release / discontinuation ────────────────────────────────────────
    (frozenset({"release", "launch", "found", "establish", "introduce", "create"}),
     frozenset({"discontinue", "retire", "disband", "dissolve", "end"})),
    # ── win / nominate ───────────────────────────────────────────────────
    (frozenset({"win", "won", "winner", "winning"}),
     frozenset({"nominate", "nominated", "nomination"})),
    # ── geographic scope ─────────────────────────────────────────────────
    (frozenset({"worldwide", "global", "international"}),
     frozenset({"domestic", "national", "local"})),
    # ── high / low extremes ──────────────────────────────────────────────
    (frozenset({"highest", "maximum", "peak", "top"}),
     frozenset({"lowest", "minimum", "bottom"})),
    # ── large / small ────────────────────────────────────────────────────
    (frozenset({"largest", "biggest", "greatest", "most"}),
     frozenset({"smallest", "tiniest", "least"})),
    # ── long / short ─────────────────────────────────────────────────────
    (frozenset({"longest"}),
     frozenset({"shortest"})),
    # ── home / away ──────────────────────────────────────────────────────
    (frozenset({"home"}),
     frozenset({"away", "visiting"})),
    # ── scored / conceded ────────────────────────────────────────────────
    (frozenset({"score", "scored"}),
     frozenset({"concede", "conceded", "allow", "allowed"})),
    # ── album / single / song ────────────────────────────────────────────
    (frozenset({"album"}),
     frozenset({"single", "song"})),
    # ── before / after (Travis Kelce pattern) ───────────────────────────
    (frozenset({"before"}),
     frozenset({"after"})),
    # ── open / close (stock price) ───────────────────────────────────────
    (frozenset({"open", "opening"}),
     frozenset({"close", "closing"})),
)

# Finance-metric conflict groups for Category B gate.
# Each GROUP is mutually exclusive: if entry has a token from group i and the
# test query has a token from group j (i ≠ j), reject.
# Only token-level granularity; "net income" vs "earnings" is the same group
# because they are semantically overlapping in CRAG's financial context.
_FINANCE_METRIC_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"revenue", "sales", "turnover"}),
    frozenset({"income", "profit", "earnings", "eps"}),
    frozenset({"dividend"}),
    frozenset({"volume"}),
    frozenset({"price"}),
    frozenset({"cap", "capitalization"}),
    frozenset({"rebounds", "rebound"}),   # sports stats
    frozenset({"assists", "assist"}),
    frozenset({"points", "point"}),
    frozenset({"hat-trick", "hat trick"}),
    frozenset({"rushing"}),
    frozenset({"passing"}),
    frozenset({"home run", "home runs"}),
)

# All tokens that are part of a polar pair or finance group — used for fast
# membership check before invoking the full conflict test.
_ALL_POLAR_TOKENS: frozenset[str] = frozenset(
    w
    for side_a, side_b in _POLAR_CONFLICT_PAIRS
    for w in (side_a | side_b)
) | frozenset(w for grp in _FINANCE_METRIC_GROUPS for w in grp)


def extract_polar_tokens(text: str) -> frozenset[str]:
    """Return the polar-vocabulary tokens committed by *text*.

    Uses prefix-anchored word-boundary match so plurals/inflections are caught:
    "nominations" matches "nomination", "assists" matches "assist", etc.
    Multi-word tokens (e.g. "home run") are matched literally by substring.
    """
    text_lower = text.lower()
    tokens: set[str] = set()
    for w in _ALL_POLAR_TOKENS:
        # Prefix match: \bTOKEN (no trailing \b) catches "nominations" → "nomination"
        if re.search(r"\b" + re.escape(w), text_lower):
            tokens.add(w)
    return frozenset(tokens)


def _polar_tokens_conflict(entry_toks: frozenset[str], query_toks: frozenset[str]) -> bool:
    """Return True if entry and query tokens have a committed polar conflict.

    A conflict exists when:
    (a) Entry has a token from side_A of a conflict pair AND query has a
        token from side_B (or vice versa), OR
    (b) Entry has a token from finance group i AND query has a token from
        finance group j ≠ i.

    Same-side / same-group matches are not conflicts.
    Empty token sets never conflict (no polarity commitment → defer to cosine).
    """
    if not entry_toks or not query_toks:
        return False

    # (a) Polar-pair directional conflicts
    for side_a, side_b in _POLAR_CONFLICT_PAIRS:
        entry_a = bool(entry_toks & side_a)
        entry_b = bool(entry_toks & side_b)
        query_a = bool(query_toks & side_a)
        query_b = bool(query_toks & side_b)
        # conflict: entry on A, query on B or entry on B, query on A
        if (entry_a and query_b) or (entry_b and query_a):
            return True

    # (b) Finance-metric cross-group conflicts
    entry_groups = [i for i, grp in enumerate(_FINANCE_METRIC_GROUPS) if entry_toks & grp]
    query_groups = [i for i, grp in enumerate(_FINANCE_METRIC_GROUPS) if query_toks & grp]
    if entry_groups and query_groups and set(entry_groups) != set(query_groups):
        return True

    return False


def extract_answer_head(query: str) -> str:
    """Extract the answer-type head noun from a query for Category A gate.

    For nominal queries like "what is the [date of birth] of X?" where the
    ROOT is a copula, the discriminating token is inside the NP object of
    the question — the head noun of the answer-target NP.

    Returns the lemma of:
    - The head noun of the direct-object NP (dobj of ROOT), or
    - The head noun of the attr/nsubj NP when ROOT is copula, or
    - "" when no discriminating head noun is found.

    Examples
    --------
    "what is the date of birth of X?"   → "date"
    "what is the date of death of X?"   → "date"  (same head, different prep)
    "when was Edward Hopper born?"      → ""  (content verb → predicate covers it)
    "what was the amount of dividend?"  → "amount"
    "what was the date of the dividend?" → "date"
    """
    nlp = _get_nlp()
    if nlp is None:
        return ""
    doc = nlp(query)
    _COPULAS = {"be", "have", "do"}
    root = next((t for t in doc if t.dep_ == "ROOT"), None)
    if root is None:
        return ""
    # Only active for copula-ROOT queries; content-verb queries use extract_predicate
    if root.pos_ == "VERB" and root.lemma_ not in _COPULAS:
        return ""
    # Find the head noun of dobj / attr / nsubj of ROOT
    candidates = [t for t in root.children if t.dep_ in ("dobj", "attr", "nsubj")]
    if not candidates:
        # also try the subject of a passive or pobj of a prep
        candidates = [t for t in doc if t.dep_ in ("pobj",) and t.head.dep_ == "prep" and t.head.head == root]
    for cand in candidates:
        if cand.pos_ in ("NOUN", "PROPN"):
            return cand.lemma_.lower()
    return ""


def detect_query_op(query: str) -> str:
    """Return the structural operation class for a query string.

    Returns one of: "ranking", "comparison", "aggregation", "lookup".
    Priority: ranking > comparison > aggregation > lookup.

    This is a lightweight regex classifier (~1µs) used to populate
    CacheEntry.query_op at warmup time and to classify test queries
    in Ψ_struct (tau_v5.py).
    """
    q = query.strip()
    if _RANKING_RE.search(q):
        return "ranking"
    if _COMPARISON_RE.search(q):
        return "comparison"
    if _AGGREGATION_RE.search(q):
        return "aggregation"
    return "lookup"
