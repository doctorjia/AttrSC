"""JSON-friendly persistence schema for ``attrsc.CacheEntry``.

This module defines the on-disk mirror of the runtime ``CacheEntry``
class. The runtime object is the source of truth inside a session;
``EntryRecord`` exists purely so the cache state can be saved / loaded
without ``pickle`` (JSON and SQLite both).

The conversion is a deliberate one-way projection during round-trips:
the runtime type carries numpy arrays, frozensets, sets and tuples;
``EntryRecord`` carries JSON-safe lists, strings, and floats.

Functions
---------

``from_entry(entry)``
    project a runtime ``CacheEntry`` to an ``EntryRecord``.
``to_entry(record)``
    reconstruct a runtime ``CacheEntry`` from an ``EntryRecord``.

Both functions are deliberately minimal stubs in this phase — the
``attrsc.cache.CacheEntry`` class lives in a sibling work group
(``wg-attrsc-core`` -> ``attrsc/cache/entry.py``). When that module
exists, the bodies of these helpers will be wired up to convert every
field; until then, they are documented builders that raise
``NotImplementedError`` if invoked, so callers don't accidentally rely
on a half-built round-trip.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

# Schema version constant. Increment when the on-disk format changes
# in a non-backwards-compatible way. JSONStore and SQLiteStore both
# read/write this key.
SCHEMA_VERSION: int = 1


class PayloadRecord(BaseModel):
    """JSON-safe mirror of ``AttrPayload``.

    Embeddings are stored as ``list[float]`` (round-trip lossless for
    float32). The ``value`` field is kept as raw JSON-safe data — the
    caller is responsible for converting to/from structured types
    (e.g. tuple[float, float] for time ranges).
    """

    value: Any = None
    raw_text: str = ""
    embedding: Optional[list[float]] = None


class BucketRecord(BaseModel):
    """JSON-safe mirror of ``AttributeBucket``."""

    attr_type: str
    payloads: list[PayloadRecord] = Field(default_factory=list)


class EntryRecord(BaseModel):
    """JSON-friendly mirror of ``attrsc.cache.CacheEntry``.

    Every field of the runtime ``CacheEntry`` is represented here as a
    JSON-safe type. ``to_entry`` / ``from_entry`` project between the
    two representations.
    """

    entry_id: str
    query: str
    answer: str
    query_embedding: list[float]
    answer_embedding: Optional[list[float]] = None
    buckets: list[BucketRecord] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = 0.7
    created_at: float = 0.0
    last_hit_at: float = 0.0
    hit_count: int = 0
    priority: str = "derived"
    time_ranges: list[list[float]] = Field(default_factory=list)
    numeric_vals: list[float] = Field(default_factory=list)
    answer_token_len: int = 0
    content_tokens: list[str] = Field(default_factory=list)
    # v5 query-level metadata (preserved verbatim from CacheEntry)
    query_op: str = "lookup"
    predicate: str = ""
    has_deictic: bool = False
    polar_tokens: list[str] = Field(default_factory=list)
    answer_head: str = ""
    # Tier-2 online stats (preserved verbatim from CacheEntry)
    tier2_exposure_count: int = 0
    tier2_cos_sum: float = 0.0
    # Per-entry learner (ablation surface; preserved for round-trip)
    learner_observations: list[Any] = Field(default_factory=list)
    learner_coefs: Optional[list[float]] = None
    learner_pending: int = 0


def from_entry(entry: Any) -> EntryRecord:
    """Project a runtime ``CacheEntry`` to a JSON-safe ``EntryRecord``.

    Note
    ----
    This function is a documented builder stub in this phase. It will
    be wired up to perform the real conversion once
    ``attrsc.cache.CacheEntry`` exists. Calling it now raises
    ``NotImplementedError`` so callers don't accidentally rely on a
    half-built round-trip.
    """
    raise NotImplementedError(
        "attrsc.persistence.schema.from_entry is wired up in a later phase "
        "once attrsc.cache.CacheEntry is available."
    )


def to_entry(record: EntryRecord) -> Any:
    """Reconstruct a runtime ``CacheEntry`` from a JSON-safe record.

    Note
    ----
    This function is a documented builder stub in this phase. It will
    be wired up to perform the real conversion once
    ``attrsc.cache.CacheEntry`` exists. Calling it now raises
    ``NotImplementedError`` so callers don't accidentally rely on a
    half-built round-trip.
    """
    raise NotImplementedError(
        "attrsc.persistence.schema.to_entry is wired up in a later phase "
        "once attrsc.cache.CacheEntry is available."
    )