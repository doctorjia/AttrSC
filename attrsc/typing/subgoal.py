"""JSON-friendly normalised view of a SubGoal (no embeddings).

`SubGoalPattern` is a frozen dataclass that flattens every SubGoal
subclass into a stable JSON representation suitable for:

* inspection (CLI display, debugging);
* cache-key construction (deterministic fingerprint for sub-goal sets);
* cross-version round-tripping when the underlying pydantic schema
  changes (the pattern fields are stable strings/floats only).

It deliberately does NOT carry embeddings — embeddings live on
`CacheEntry` / `AttrPayload` and are persisted separately by
`attrsc.persistence`. The pattern is purely a schema-level fingerprint.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Optional

from ..decompose.schema import (
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    RawSubGoal,
    SemanticSubGoal,
    SubGoal,
    TimeSubGoal,
)


@dataclass(frozen=True)
class SubGoalPattern:
    """Stable JSON-safe view of one SubGoal.

    Fields are normalised so the dataclass is hashable and JSON-round-
    trippable. ``None`` placeholders are kept for every kind of sub-goal
    even if the source subclass doesn't use them, so the field set is
    uniform across types.
    """

    type: str          # AttrType value, e.g. "entity"
    op: str            # Op value, e.g. "lookup"
    value: Optional[str]      # EntitySubGoal.value / GeoSubGoal.name / RawSubGoal.description / SemanticSubGoal.description / str(NumericSubGoal.value)
    start: Optional[str]      # TimeSubGoal.start
    end: Optional[str]        # TimeSubGoal.end
    unit: Optional[str]       # NumericSubGoal.unit
    confidence: float         # source.confidence (clipped to [0, 1])

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #

    @classmethod
    def from_subgoal(cls, g: SubGoal) -> "SubGoalPattern":
        """Normalise any SubGoal subclass into a SubGoalPattern.

        Unknown subclasses fall back to a raw/text-style pattern using
        ``g.model_dump(mode="json")`` to extract whatever fields are
        present. Embeddings (if any) are discarded — patterns never
        carry vectors.
        """
        if isinstance(g, EntitySubGoal):
            return cls(
                type=str(g.type.value if hasattr(g.type, "value") else g.type),
                op=str(g.op.value if hasattr(g.op, "value") else g.op),
                value=str(g.value) if g.value is not None else None,
                start=None,
                end=None,
                unit=None,
                confidence=float(g.confidence),
            )
        if isinstance(g, TimeSubGoal):
            return cls(
                type=str(g.type.value if hasattr(g.type, "value") else g.type),
                op=str(g.op.value if hasattr(g.op, "value") else g.op),
                value=None,
                start=g.start,
                end=g.end,
                unit=None,
                confidence=float(g.confidence),
            )
        if isinstance(g, NumericSubGoal):
            return cls(
                type=str(g.type.value if hasattr(g.type, "value") else g.type),
                op=str(g.op.value if hasattr(g.op, "value") else g.op),
                value=str(g.value),
                start=None,
                end=None,
                unit=g.unit,
                confidence=float(g.confidence),
            )
        if isinstance(g, GeoSubGoal):
            return cls(
                type=str(g.type.value if hasattr(g.type, "value") else g.type),
                op=str(g.op.value if hasattr(g.op, "value") else g.op),
                value=g.name,
                start=None,
                end=None,
                unit=None,
                confidence=float(g.confidence),
            )
        if isinstance(g, RawSubGoal):
            return cls(
                type=str(g.type.value if hasattr(g.type, "value") else g.type),
                op=str(g.op.value if hasattr(g.op, "value") else g.op),
                value=g.description,
                start=None,
                end=None,
                unit=None,
                confidence=float(g.confidence),
            )
        if isinstance(g, SemanticSubGoal):
            return cls(
                type=str(g.type.value if hasattr(g.type, "value") else g.type),
                op=str(g.op.value if hasattr(g.op, "value") else g.op),
                value=g.description,
                start=None,
                end=None,
                unit=None,
                confidence=float(g.confidence),
            )
        # Unknown / future subclass — fall back to a pydantic dump.
        try:
            d = g.model_dump(mode="json")  # type: ignore[attr-defined]
        except Exception:
            d = getattr(g, "__dict__", {}) or {}
        return cls(
            type=str(d.get("type", "raw")),
            op=str(d.get("op", "lookup")),
            value=d.get("value") or d.get("description") or d.get("name"),
            start=d.get("start"),
            end=d.get("end"),
            unit=d.get("unit"),
            confidence=float(d.get("confidence", 1.0)),
        )

    # ------------------------------------------------------------------ #
    # JSON helpers
    # ------------------------------------------------------------------ #

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict suitable for ``json.dumps``.

        None values are preserved as JSON ``null`` so the field set is
        stable across types.
        """
        return {
            "type": self.type,
            "op": self.op,
            "value": self.value,
            "start": self.start,
            "end": self.end,
            "unit": self.unit,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SubGoalPattern":
        """Inverse of :py:meth:`to_dict`."""
        return cls(
            type=str(d.get("type", "raw")),
            op=str(d.get("op", "lookup")),
            value=d.get("value"),
            start=d.get("start"),
            end=d.get("end"),
            unit=d.get("unit"),
            confidence=float(d.get("confidence", 1.0)),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "SubGoalPattern":
        return cls.from_dict(json.loads(s))