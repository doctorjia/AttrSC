"""Public pipeline: decompose -> cache lookup -> (hit: compose) | (miss: LLM). No RAG."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from .answer import compose_answer
from .cache.attrsc import AttrSC, LookupState
from .cache.entry import AttrPayload, AttributeBucket, CacheEntry
from .decompose.rule_based import RuleBasedDecomposer, parse_ts_range
from .decompose.schema import (
    AttrType,
    Decomposition,
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    RawSubGoal,
    SemanticSubGoal,
    TimeSubGoal,
)
from .llm.base import LLMBackend, LLMResponse
from .persistence import BucketRecord, EntryRecord, PayloadRecord

# Fixed dimension for the deterministic hash-based encoder used as a
# fallback when no real TextEncoder is wired up.  This only matters for
# the smoke-test path; production deployments are expected to plug a
# real encoder into the cache lookup flow.
_EMBED_DIM = 768


@dataclass
class PipelineResult:
    """Outcome of a single ``AttrSCPipeline.run(query)`` call."""

    answer: str
    cache_hit: bool
    decomposed_subgoals: Decomposition


def build_prompt(query: str, decomposed: Decomposition) -> str:
    """Compose the prompt sent to the LLM on a cache miss. Pure function (no I/O).

    Renders the decomposed sub-goals as a bullet list, then asks the LLM
    to answer the original query using only its own knowledge (no
    retrieved context — this is the no-RAG pipeline).
    """
    bullets: list[str] = []
    for sg in decomposed.sub_goals:
        if isinstance(sg, EntitySubGoal):
            bullets.append(f"- {sg.type.value}: {sg.value}")
        elif isinstance(sg, GeoSubGoal):
            bullets.append(f"- geo: {sg.name}")
        elif isinstance(sg, TimeSubGoal):
            bullets.append(f"- time: {sg.start}..{sg.end}")
        elif isinstance(sg, NumericSubGoal):
            suffix = f" {sg.unit}" if sg.unit else ""
            bullets.append(f"- numeric: {sg.value}{suffix}")
        elif isinstance(sg, RawSubGoal):
            bullets.append(f"- raw: {sg.description}")
        elif isinstance(sg, SemanticSubGoal):
            bullets.append(f"- semantic: {sg.description}")
        else:
            bullets.append(f"- sub-goal: {sg}")
    if not bullets:
        bullets.append("- (no sub-goals extracted)")

    return (
        "You are answering a single user query.\n"
        "Use only your own knowledge — no external retrieval is available.\n\n"
        "Sub-goals:\n"
        + "\n".join(bullets)
        + "\n\n"
        + f"Query: {query}\n\n"
        + "Answer:"
    )


def _hash_encode(text: str, dim: int = _EMBED_DIM) -> np.ndarray:
    """Deterministic hash-based encoder for offline tests.

    Two identical strings produce identical unit-normalized float32
    vectors.  This guarantees the smoke-test path: identical queries
    yield ``cos(query_emb, entry.query_emb) == 1.0`` (well above the
    default ``cosine_threshold=0.85``), so a MISS followed by an insert
    is served as a HIT on the next identical query.

    Production deployments should replace this with a real text encoder
    (e.g. ``attrsc.encoders.TextEncoder``); the cache lookup API takes
    any unit-normalised ``np.ndarray``.
    """
    if not text:
        arr = np.zeros(dim, dtype=np.float32)
    else:
        needed = dim * 4
        h = text.encode("utf-8")
        buf = bytearray()
        while len(buf) < needed:
            h = hashlib.sha256(h).digest()
            buf.extend(h)
        arr = np.frombuffer(bytes(buf[:needed]), dtype=np.uint8).astype(np.float32)
        arr = (arr - 127.5) / 127.5
        arr = arr[:dim]
    norm = float(np.linalg.norm(arr)) + 1e-9
    return (arr / norm).astype(np.float32)


class AttrSCPipeline:
    """Orchestrate the three-step pipeline.

    On each ``run(query)``:

    1. Decompose the query into typed sub-goals.
    2. Two-tier cache lookup: Tier 1 hard gate -> Tier 2 cosine.
    3. Answer shaping:
       - HIT  -> return ``entry.answer`` verbatim via ``compose_answer``.
       - MISS -> build a prompt, call ``self.llm.generate(prompt)``,
                 insert a fresh ``CacheEntry``, persist.
    """

    def __init__(
        self,
        llm: LLMBackend,
        cache_store,  # JSONStore | SQLiteStore
        decomposer: Optional[Any] = None,
        encoder: Callable[[str], np.ndarray] | None = None,
        cosine_threshold: float = 0.85,
    ) -> None:
        self.llm = llm
        self.cache_store = cache_store
        self.encoder = encoder or _hash_encode
        self.cosine_threshold = cosine_threshold

        # 1. Load existing entries (returns EntryRecord today; from_entry
        # is a stub so the JSON layer surfaces EntryRecord, not the
        # runtime CacheEntry).
        loaded = cache_store.load()

        # 2. Construct AttrSC + keep an EntryRecord mirror for save().
        self.cache = AttrSC()
        self.entries: list[EntryRecord] = []
        for record in loaded:
            if isinstance(record, EntryRecord):
                cache_entry = _record_to_entry(record)
                self.entries.append(record)
            else:
                # Already a CacheEntry (when persistence.from_entry is wired).
                cache_entry = record
                self.entries.append(_entry_to_record(cache_entry))
            self.cache.insert(cache_entry)

        # 3. Build a decomposer if none supplied.  Default to the
        # deterministic RuleBasedDecomposer; if a real LLM is available
        # the caller can pass ``Decomposer(llm=llm)`` instead.
        if decomposer is None:
            decomposer = RuleBasedDecomposer()
        self.decomposer = decomposer

    # ------------------------------------------------------------------ #
    # main entry point
    # ------------------------------------------------------------------ #
    def run(self, query: str) -> PipelineResult:
        # 1. Decompose
        decomposed = self.decomposer(query)

        # 2. Encode query (hash-based fallback; production uses a real encoder)
        query_emb = np.asarray(self.encoder(query), dtype=np.float32)

        # 3. Two-tier cache lookup
        result = self.cache.lookup_two_tier(
            decomposed.sub_goals,
            query_emb,
            cosine_threshold=self.cosine_threshold,
            test_content_tokens=decomposed.content_tokens,
        )

        if result.state == LookupState.ALL and result.chosen_entries:
            entry = result.chosen_entries[0]
            return PipelineResult(
                answer=compose_answer(entry, query),
                cache_hit=True,
                decomposed_subgoals=decomposed,
            )

        # ---- MISS path: invoke LLM, insert, persist ----
        prompt = build_prompt(query, decomposed)
        raw = self.llm.generate(prompt)
        answer = raw.text if isinstance(raw, LLMResponse) else str(raw)

        cache_entry = self._insert_cache(query, decomposed, answer, query_emb)
        record = _entry_to_record(cache_entry)
        self.entries.append(record)
        self.cache_store.save(self.entries)

        return PipelineResult(
            answer=answer,
            cache_hit=False,
            decomposed_subgoals=decomposed,
        )

    # ------------------------------------------------------------------ #
    # cache write-back (MISS only)
    # ------------------------------------------------------------------ #
    def _insert_cache(
        self,
        query: str,
        decomposed: Decomposition,
        answer: str,
        query_emb: np.ndarray,
    ) -> CacheEntry:
        """Build a CacheEntry from query + decomposition + answer; evidence=[]."""
        entry = build_cache_entry(query, decomposed, answer, query_emb)
        self.cache.insert(entry)
        return entry


def build_cache_entry(
    query: str,
    decomposed: Decomposition,
    answer: str,
    query_emb: np.ndarray,
) -> CacheEntry:
    """Build one fully typed cache entry without mutating a cache.

    This is shared by the online pipeline and offline evaluators so benchmark
    warmup entries exercise exactly the production insertion semantics.
    """
    entry = CacheEntry(
        query=query,
        answer=answer,
        query_embedding=query_emb,
        evidence_ids=[],
        content_tokens=set(decomposed.content_tokens),
    )

    from .decompose.rule_based import (
        detect_query_op,
        extract_answer_head,
        extract_polar_tokens,
        extract_predicate,
        has_deictic_time,
    )
    entry.query_op = detect_query_op(query)
    entry.predicate = extract_predicate(query)
    entry.has_deictic = has_deictic_time(query)
    entry.polar_tokens = extract_polar_tokens(query)
    entry.answer_head = extract_answer_head(query)

    for sg in decomposed.sub_goals:
        if isinstance(sg, EntitySubGoal):
            text = sg.value or ""
            attr_type = sg.type
            entry.add_attribute(
                attr_type,
                AttrPayload(
                    value=text,
                    embedding=_hash_encode(f"{attr_type.value}:{text}"),
                    raw_text=text,
                ),
            )
        elif isinstance(sg, GeoSubGoal):
            name = sg.name or ""
            value: Any = name
            if sg.lat is not None and sg.lon is not None:
                value = {"name": name or None, "lat": sg.lat, "lon": sg.lon}
            raw_text = name or (
                f"{sg.lat},{sg.lon}" if sg.lat is not None and sg.lon is not None else ""
            )
            entry.add_attribute(
                AttrType.GEO,
                AttrPayload(
                    value=value,
                    embedding=_hash_encode(f"geo:{raw_text}"),
                    raw_text=raw_text,
                ),
            )
        elif isinstance(sg, NumericSubGoal):
            try:
                value_float = float(sg.value)
            except (TypeError, ValueError):
                continue
            entry.numeric_vals.append(value_float)
            value: Any = value_float
            if sg.unit:
                value = {"value": value_float, "unit": sg.unit}
            entry.add_attribute(
                AttrType.NUMERIC,
                AttrPayload(
                    value=value,
                    embedding=_hash_encode(f"numeric:{value_float}:{sg.unit or ''}"),
                    raw_text=(
                        f"{value_float} {sg.unit}".strip() if sg.unit else str(value_float)
                    ),
                ),
            )
        elif isinstance(sg, TimeSubGoal):
            start_str = sg.start or ""
            end_str = sg.end or start_str
            ts_pair = parse_ts_range(start_str, end_str)
            if ts_pair is None:
                continue
            entry.time_ranges.append(ts_pair)
            entry.add_attribute(
                AttrType.TIME,
                AttrPayload(
                    value=list(ts_pair),
                    embedding=_hash_encode(f"time:{start_str}:{end_str}"),
                    raw_text=f"{start_str}..{end_str}",
                ),
            )
        elif isinstance(sg, RawSubGoal):
            text = sg.description or ""
            entry.add_attribute(
                AttrType.RAW,
                AttrPayload(
                    value=text,
                    embedding=_hash_encode(f"raw:{text}"),
                    raw_text=text,
                ),
            )

    entry.answer_token_len = len(answer.split())
    return entry


# ---------------------------------------------------------------------- #
# CacheEntry <-> EntryRecord conversions
#
# NOTE: ``attrsc.persistence.schema.from_entry`` and ``to_entry`` are
# currently NotImplementedError stubs (the persistence layer was wired
# up before the cache was lifted from ``attrhc``).  These helpers are
# the manual projection used by the pipeline; once the stubs are filled
# in, these can become thin wrappers around ``from_entry`` / ``to_entry``.
# The bug is tracked separately — see notes in the task report.
# ---------------------------------------------------------------------- #
def _entry_to_record(entry: CacheEntry) -> EntryRecord:
    """Convert a runtime CacheEntry to a JSON-safe EntryRecord."""
    buckets: list[BucketRecord] = []
    for t, b in entry.buckets.items():
        if not b.payloads:
            continue
        attr_str = t.value if hasattr(t, "value") else str(t)
        bucket = BucketRecord(
            attr_type=attr_str,
            payloads=[
                PayloadRecord(
                    value=p.value,
                    raw_text=p.raw_text,
                    embedding=p.embedding.tolist() if p.embedding is not None else None,
                )
                for p in b.payloads
            ],
        )
        buckets.append(bucket)

    return EntryRecord(
        entry_id=entry.entry_id,
        query=entry.query,
        answer=entry.answer,
        query_embedding=entry.query_embedding.tolist(),
        answer_embedding=(
            entry.answer_embedding.tolist() if entry.answer_embedding is not None else None
        ),
        buckets=buckets,
        evidence_ids=list(entry.evidence_ids),
        confidence=entry.confidence,
        created_at=entry.created_at,
        last_hit_at=entry.last_hit_at,
        hit_count=entry.hit_count,
        priority=entry.priority,
        time_ranges=[list(tr) for tr in entry.time_ranges],
        numeric_vals=list(entry.numeric_vals),
        answer_token_len=entry.answer_token_len,
        content_tokens=sorted(entry.content_tokens),
        query_op=entry.query_op,
        predicate=entry.predicate,
        has_deictic=entry.has_deictic,
        polar_tokens=sorted(entry.polar_tokens),
        answer_head=entry.answer_head,
        tier2_exposure_count=entry.tier2_exposure_count,
        tier2_cos_sum=entry.tier2_cos_sum,
        learner_observations=list(entry.learner_observations),
        learner_coefs=list(entry.learner_coefs) if entry.learner_coefs else None,
        learner_pending=entry.learner_pending,
    )


def _record_to_entry(record: EntryRecord) -> CacheEntry:
    """Convert a JSON-safe EntryRecord back to a runtime CacheEntry."""
    buckets: dict[AttrType, AttributeBucket] = {}
    for b in record.buckets:
        try:
            attr_type = AttrType(b.attr_type)
        except (KeyError, ValueError):
            continue
        bucket = AttributeBucket(attr_type=attr_type)
        for p in b.payloads:
            if p.embedding is not None:
                embedding = np.asarray(p.embedding, dtype=np.float32)
            else:
                embedding = np.zeros(_EMBED_DIM, dtype=np.float32)
            payload = AttrPayload(value=p.value, embedding=embedding, raw_text=p.raw_text)
            bucket.add(payload)
        buckets[attr_type] = bucket

    return CacheEntry(
        entry_id=record.entry_id,
        query=record.query,
        answer=record.answer,
        query_embedding=np.asarray(record.query_embedding, dtype=np.float32),
        answer_embedding=(
            np.asarray(record.answer_embedding, dtype=np.float32)
            if record.answer_embedding
            else None
        ),
        buckets=buckets,
        evidence_ids=list(record.evidence_ids),
        confidence=record.confidence,
        created_at=record.created_at,
        last_hit_at=record.last_hit_at,
        hit_count=record.hit_count,
        priority=record.priority,
        time_ranges=[tuple(tr) for tr in record.time_ranges],
        numeric_vals=list(record.numeric_vals),
        answer_token_len=record.answer_token_len,
        content_tokens=set(record.content_tokens),
        query_op=record.query_op,
        predicate=record.predicate,
        has_deictic=record.has_deictic,
        polar_tokens=frozenset(record.polar_tokens),
        answer_head=record.answer_head,
        tier2_exposure_count=record.tier2_exposure_count,
        tier2_cos_sum=record.tier2_cos_sum,
        learner_observations=list(record.learner_observations),
        learner_coefs=tuple(record.learner_coefs) if record.learner_coefs else None,
        learner_pending=record.learner_pending,
    )
