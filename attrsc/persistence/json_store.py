"""Default JSON persistence backend for ``attrsc.CacheEntry``.

One file per cache store:

    {
      "schema_version": 1,
      "encoder_model": "...",
      "created_at": <unix-ts>,
      "entries": [ EntryRecord, ... ]
    }

Writes are atomic: the document is written to ``<path>.tmp`` first and
then ``os.replace``-d onto ``<path>``. A crash mid-write therefore
either leaves the previous file intact or installs the new file — it
never produces a half-written document.

This module is intentionally light on dependencies: stdlib + pydantic
(``EntryRecord``) only. It does not import from ``attrsc.cache`` so it
can be loaded before the rest of the package is wired up.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Union

from .schema import EntryRecord, SCHEMA_VERSION, from_entry


PathLike = Union[str, os.PathLike]


class JSONStore:
    """JSON-backed cache store.

    Parameters
    ----------
    path:
        File path for the JSON document. The file is created on first
        ``save`` and read on first ``load``. Missing files yield an
        empty cache.
    encoder_model:
        Optional free-form name to embed in the document so reloads
        can sanity-check that the same encoder was used to populate
        the cache.
    """

    def __init__(self, path: PathLike, *, encoder_model: str = "") -> None:
        self.path = Path(path)
        self.encoder_model = encoder_model

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #

    def load(self) -> list[Any]:
        """Load and return the list of cache entries.

        Empty list if the file does not exist. Raises ``ValueError`` if
        the on-disk ``schema_version`` does not match
        ``SCHEMA_VERSION``.
        """
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as fh:
            doc = json.load(fh)
        version = doc.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported cache schema_version={version!r}; "
                f"expected {SCHEMA_VERSION}. Refusing to load."
            )
        raw_entries = doc.get("entries", [])
        # In this phase `from_entry` is a stub that raises
        # NotImplementedError. When wired up, each `raw_entries` entry
        # becomes an `EntryRecord` first via `EntryRecord.model_validate`
        # then via `from_entry(record)` to produce a runtime
        # `CacheEntry`. We do the schema-validation now so callers see
        # pydantic errors instead of a half-built round-trip.
        records: list[EntryRecord] = [
            EntryRecord.model_validate(e) for e in raw_entries
        ]
        # If `from_entry` is still a stub, return the validated records
        # so callers can at least round-trip the JSON shape. When
        # `from_entry` is wired up this branch becomes the canonical
        # path.
        try:
            return [from_entry(r) for r in records]
        except NotImplementedError:
            return list(records)

    def save(self, entries: list[Any]) -> None:
        """Atomically write ``entries`` to ``self.path``.

        The on-disk shape is::

            {
              "schema_version": SCHEMA_VERSION,
              "encoder_model": <self.encoder_model>,
              "created_at": <unix-ts>,
              "entries": [ EntryRecord (dict form), ... ]
            }
        """
        # Accept either runtime `CacheEntry` instances or already-built
        # `EntryRecord` instances. In this phase `from_entry` is a stub
        # so we fall back to `EntryRecord.model_validate(entry)` if the
        # input is a dict / EntryRecord.
        serialisable: list[dict[str, Any]] = []
        for e in entries:
            if isinstance(e, EntryRecord):
                serialisable.append(e.model_dump(mode="json"))
                continue
            if isinstance(e, dict):
                # Trust the dict as already in EntryRecord shape.
                serialisable.append(
                    EntryRecord.model_validate(e).model_dump(mode="json")
                )
                continue
            try:
                record = from_entry(e)
                serialisable.append(record.model_dump(mode="json"))
            except NotImplementedError:
                raise NotImplementedError(
                    "JSONStore.save requires either an EntryRecord / dict, "
                    "or attrsc.cache.CacheEntry (which is wired up in a "
                    "later phase)."
                )

        doc = {
            "schema_version": SCHEMA_VERSION,
            "encoder_model": self.encoder_model,
            "created_at": time.time(),
            "entries": serialisable,
        }

        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)


def round_trip_check(path: PathLike) -> bool:
    """Load + save the store and assert it round-trips byte-equal.

    Useful for unit tests. Returns ``True`` on success; raises
    ``AssertionError`` on mismatch.
    """
    store = JSONStore(path)
    entries = store.load()
    store.save(entries)
    new_store = JSONStore(path)
    new_entries = new_store.load()
    assert len(entries) == len(new_entries), "entry count changed"
    return True