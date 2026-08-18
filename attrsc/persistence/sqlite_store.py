"""Optional SQLite persistence backend for ``attrsc.CacheEntry``.

Single table ``entries``. Embeddings are stored as BLOBs with a
``uint32_le dim`` header so the embedding dimension is recoverable on
load (``np.frombuffer`` after stripping the header). All other list-
shaped fields are stored as JSON TEXT columns.

This module is intentionally light on dependencies: stdlib + pydantic
(``EntryRecord``) only. It does not import from ``attrsc.cache`` so it
can be loaded before the rest of the package is wired up.
"""

from __future__ import annotations

import json
import sqlite3
import struct
from pathlib import Path
from typing import Any, Optional, Union

from .schema import BucketRecord, EntryRecord, SCHEMA_VERSION, from_entry, to_entry

PathLike = Union[str, "os.PathLike[str]"]


# BLOB layout used for query_embedding / answer_embedding:
#   <uint32_le dim><float32*dim bytes>
# This header lets us recover the embedding dimension on load (numpy
# tobytes() drops the shape).
_BLOB_DIM_FMT = "<I"
_BLOB_DIM_BYTES = struct.calcsize(_BLOB_DIM_FMT)


def _embed_to_blob(emb: Optional[list[float]]) -> Optional[bytes]:
    if emb is None:
        return None
    dim = len(emb)
    return struct.pack(_BLOB_DIM_FMT, dim) + struct.pack(f"<{dim}f", *emb)


def _blob_to_embed(blob: Optional[bytes]) -> Optional[list[float]]:
    if blob is None:
        return None
    (dim,) = struct.unpack(_BLOB_DIM_FMT, blob[:_BLOB_DIM_BYTES])
    raw = blob[_BLOB_DIM_BYTES : _BLOB_DIM_BYTES + dim * 4]
    return list(struct.unpack(f"<{dim}f", raw))


class SQLiteStore:
    """SQLite-backed cache store.

    Parameters
    ----------
    path:
        File path for the SQLite database. Created on first ``save``.
    encoder_model:
        Optional free-form name stored in the document; reserved for
        future reload-sanity-checks (the SQLite table does not yet
        carry this metadata; only ``SCHEMA_VERSION`` is enforced).
    """

    def __init__(self, path: PathLike, *, encoder_model: str = "") -> None:
        self.path = Path(path)
        self.encoder_model = encoder_model

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS entries (
                entry_id TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                answer TEXT NOT NULL,
                query_embedding BLOB,
                answer_embedding BLOB,
                buckets_json TEXT,
                evidence_ids_json TEXT,
                confidence REAL,
                created_at REAL,
                last_hit_at REAL,
                hit_count INTEGER,
                priority TEXT,
                time_ranges_json TEXT,
                numeric_vals_json TEXT,
                answer_token_len INTEGER,
                content_tokens_json TEXT,
                tier2_exposure_count INTEGER,
                tier2_cos_sum REAL,
                query_op TEXT,
                predicate TEXT,
                has_deictic INTEGER,
                polar_tokens_json TEXT,
                answer_head TEXT
            )
            """
        )
        conn.commit()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> EntryRecord:
        """Map one SELECT row back into an ``EntryRecord``."""
        return EntryRecord(
            entry_id=row["entry_id"],
            query=row["query"],
            answer=row["answer"],
            query_embedding=_blob_to_embed(row["query_embedding"]) or [],
            answer_embedding=_blob_to_embed(row["answer_embedding"]),
            buckets=[BucketRecord.model_validate(b) for b in json.loads(row["buckets_json"] or "[]")],
            evidence_ids=json.loads(row["evidence_ids_json"] or "[]"),
            confidence=float(row["confidence"] or 0.0),
            created_at=float(row["created_at"] or 0.0),
            last_hit_at=float(row["last_hit_at"] or 0.0),
            hit_count=int(row["hit_count"] or 0),
            priority=row["priority"] or "derived",
            time_ranges=json.loads(row["time_ranges_json"] or "[]"),
            numeric_vals=json.loads(row["numeric_vals_json"] or "[]"),
            answer_token_len=int(row["answer_token_len"] or 0),
            content_tokens=json.loads(row["content_tokens_json"] or "[]"),
            query_op=row["query_op"] or "lookup",
            predicate=row["predicate"] or "",
            has_deictic=bool(row["has_deictic"]),
            polar_tokens=json.loads(row["polar_tokens_json"] or "[]"),
            answer_head=row["answer_head"] or "",
            tier2_exposure_count=int(row["tier2_exposure_count"] or 0),
            tier2_cos_sum=float(row["tier2_cos_sum"] or 0.0),
        )

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #

    def load(self) -> list[Any]:
        """Load and return the list of cache entries.

        Empty list if the database (or its ``entries`` table) does not
        exist yet. ``schema_version`` is enforced via the database
        header; SQLiteStore currently uses SQLite's ``user_version``
        PRAGMA so future migrations have a clean handle.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            self._ensure_schema(conn)
            cur = conn.execute("PRAGMA user_version")
            (version,) = cur.fetchone()
            if version and version != SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported cache schema_version={version!r}; "
                    f"expected {SCHEMA_VERSION}. Refusing to load."
                )
            rows = conn.execute("SELECT * FROM entries ORDER BY created_at").fetchall()
        finally:
            conn.close()

        records = [self._row_to_record(r) for r in rows]
        try:
            return [to_entry(r) for r in records]
        except NotImplementedError:
            return list(records)

    def save(self, entries: list[Any]) -> None:
        """Replace the ``entries`` table with the given list.

        Wrapped in a single transaction so a mid-write crash leaves the
        previous database intact.
        """
        # Normalise each entry to an EntryRecord.
        records: list[EntryRecord] = []
        for e in entries:
            if isinstance(e, EntryRecord):
                records.append(e)
                continue
            if isinstance(e, dict):
                records.append(EntryRecord.model_validate(e))
                continue
            try:
                rec = from_entry(e)
                # `from_entry` may return a runtime CacheEntry; coerce.
                if isinstance(rec, EntryRecord):
                    records.append(rec)
                else:
                    records.append(EntryRecord.model_validate(rec))
            except NotImplementedError:
                raise NotImplementedError(
                    "SQLiteStore.save requires either an EntryRecord / dict, "
                    "or attrsc.cache.CacheEntry (which is wired up in a "
                    "later phase)."
                )

        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            self._ensure_schema(conn)
            # SQLite doesn't accept parameterised PRAGMA values, so format
            # the integer directly. SCHEMA_VERSION is a module-level int
            # literal — never user input — so this is safe.
            conn.execute(f"PRAGMA user_version = {int(SCHEMA_VERSION)}")
            conn.execute("BEGIN")
            conn.execute("DELETE FROM entries")
            conn.executemany(
                """
                INSERT INTO entries (
                    entry_id, query, answer,
                    query_embedding, answer_embedding,
                    buckets_json, evidence_ids_json,
                    confidence, created_at, last_hit_at, hit_count, priority,
                    time_ranges_json, numeric_vals_json, answer_token_len,
                    content_tokens_json,
                    tier2_exposure_count, tier2_cos_sum,
                    query_op, predicate, has_deictic, polar_tokens_json,
                    answer_head
                ) VALUES (
                    ?, ?, ?,
                    ?, ?,
                    ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?,
                    ?, ?,
                    ?, ?, ?, ?,
                    ?
                )
                """,
                [
                    (
                        r.entry_id,
                        r.query,
                        r.answer,
                        _embed_to_blob(r.query_embedding),
                        _embed_to_blob(r.answer_embedding),
                        json.dumps([b.model_dump(mode="json") for b in r.buckets]),
                        json.dumps(r.evidence_ids),
                        r.confidence,
                        r.created_at,
                        r.last_hit_at,
                        r.hit_count,
                        r.priority,
                        json.dumps(r.time_ranges),
                        json.dumps(r.numeric_vals),
                        r.answer_token_len,
                        json.dumps(sorted(r.content_tokens)),
                        r.tier2_exposure_count,
                        r.tier2_cos_sum,
                        r.query_op,
                        r.predicate,
                        int(r.has_deictic),
                        json.dumps(sorted(r.polar_tokens)),
                        r.answer_head,
                    )
                    for r in records
                ],
            )
            conn.commit()
        finally:
            conn.close()