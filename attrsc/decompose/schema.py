"""Typed sub-goal schema for adaptive query decomposition (PDF slide 11).

Schema 4 channels:
  * entity / categorical type
  * time type
  * numeric / geographic type
  * raw-text fallback
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Union

from pydantic import BaseModel, Field, field_validator


class AttrType(str, Enum):
    ENTITY = "entity"
    CATEGORY = "category"
    TIME = "time"
    NUMERIC = "numeric"
    GEO = "geo"
    RAW = "raw"
    SEMANTIC = "semantic"


# Types whose values are deterministic constraints at Tier 1.  RAW and
# SEMANTIC deliberately stay outside this set: they are free text fallbacks
# and must be decided by Tier 2 semantic similarity, not bucket presence.
HARD_GATE_ATTR_TYPES: frozenset[AttrType] = frozenset({
    AttrType.ENTITY,
    AttrType.CATEGORY,
    AttrType.TIME,
    AttrType.NUMERIC,
    AttrType.GEO,
})


class Op(str, Enum):
    EXISTENCE = "existence"
    COMPARISON = "comparison"
    AGGREGATION = "aggregation"
    RANKING = "ranking"
    CLUSTERING = "clustering"
    TEMPORAL_DIFF = "temporal_diff"
    LOOKUP = "lookup"


class EntitySubGoal(BaseModel):
    type: Literal[AttrType.ENTITY, AttrType.CATEGORY]
    value: str
    relation: str | None = None  # predicate verb lemma (from dep parse)
    tail: str | None = None      # question focus word (what/when/where/...)
    op: Op = Op.LOOKUP
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class TimeSubGoal(BaseModel):
    type: Literal[AttrType.TIME] = AttrType.TIME
    # ISO 8601 interval start..end; if point-in-time, start == end
    start: str | None = None
    end: str | None = None
    granularity: Literal["year", "quarter", "month", "day", "hour"] | None = None
    op: Op = Op.LOOKUP
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("end")
    @classmethod
    def _check_interval(cls, v, info):
        start = info.data.get("start")
        if v is not None and start is not None and v < start:
            raise ValueError("end < start")
        return v


class NumericSubGoal(BaseModel):
    type: Literal[AttrType.NUMERIC] = AttrType.NUMERIC
    value: float
    unit: str | None = None
    op: Op = Op.LOOKUP
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class GeoSubGoal(BaseModel):
    type: Literal[AttrType.GEO] = AttrType.GEO
    name: str | None = None
    lat: float | None = None
    lon: float | None = None
    op: Op = Op.LOOKUP
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class RawSubGoal(BaseModel):
    type: Literal[AttrType.RAW] = AttrType.RAW
    description: str
    op: Op = Op.LOOKUP
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class SemanticSubGoal(BaseModel):
    """Captures the overall semantic intent of a query beyond typed attributes.

    Used when the query has no discrete entities/time/numeric values but has
    a clear semantic topic (e.g. "explain the differences between X and Y").
    Matching is done against the cache entry's query_embedding (not a bucket),
    making this a semantic recall gate over the whole cache.
    """
    type: Literal[AttrType.SEMANTIC] = AttrType.SEMANTIC
    description: str  # free-form semantic intent description
    op: Op = Op.LOOKUP
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


SubGoal = Union[EntitySubGoal, TimeSubGoal, NumericSubGoal, GeoSubGoal, RawSubGoal, SemanticSubGoal]


class Decomposition(BaseModel):
    sub_goals: list[SubGoal] = Field(default_factory=list)
    raw_query: str = ""
    # v2: lemmatized lowercase content tokens (NOUN/PROPN/VERB/ADJ minus
    # stopwords).  Used by hard gate's noun-overlap Jaccard check to
    # detect queries that share most content words but differ on key
    # ones — a signal that survives typed-attribute extraction failure
    # (e.g. when spaCy NER misses tickers but a noun like "week" still
    # gets tagged).
    content_tokens: set[str] = Field(default_factory=set)

    @property
    def active_types(self) -> set[AttrType]:
        return {g.type for g in self.sub_goals}

    def __len__(self) -> int:
        return len(self.sub_goals)

    def to_records(self) -> list[dict[str, Any]]:
        return [g.model_dump(mode="json") for g in self.sub_goals]
