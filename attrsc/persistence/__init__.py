"""JSON (default) + SQLite persistence for ``attrsc.CacheEntry``. No pickle.

The persistence layer is intentionally decoupled from the cache
implementation so that:

* the cache can be loaded before the runtime objects exist (useful
  for schema migration / inspection);
* the on-disk format can evolve without breaking the in-memory
  representation;
* tests can swap backends via duck typing.

Public surface:

* :class:`EntryRecord` — JSON-friendly mirror of ``CacheEntry``.
* :class:`JSONStore` — file-on-disk backend (default).
* :class:`SQLiteStore` — optional backend (stdlib sqlite3 only).
"""

from .schema import EntryRecord, BucketRecord, PayloadRecord, SCHEMA_VERSION
from .json_store import JSONStore
from .sqlite_store import SQLiteStore

__all__ = [
    "EntryRecord",
    "BucketRecord",
    "PayloadRecord",
    "SCHEMA_VERSION",
    "JSONStore",
    "SQLiteStore",
]