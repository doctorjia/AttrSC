"""Content (document) database (PDF slide 19).

A simple in-memory dense store with optional FAISS acceleration.

API:
    db = ContentDB(dim=768)
    db.add(doc_id, text, embedding, meta=...)
    db.add_many(docs)
    hits = db.search(q_emb, top_k=10)
    db.get(doc_id)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np


@dataclass
class Document:
    doc_id: str
    text: str
    embedding: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)
    # Typed attribute fields populated by DocEnricher.
    # When empty, SkylineRetriever falls back to text-cosine phi.
    entity_embs: list[np.ndarray] = field(default_factory=list)
    time_ranges: list[tuple[float, float]] = field(default_factory=list)
    numeric_vals: list[float] = field(default_factory=list)
    geo_embs: list[np.ndarray] = field(default_factory=list)
    # Raw name strings for AttributeIndex exact matching (populated by DocEnricher)
    entity_names: list[str] = field(default_factory=list)
    geo_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.embedding = np.asarray(self.embedding, dtype=np.float32)


class ContentDB:
    def __init__(self, dim: int = 768, use_faiss: bool = False) -> None:
        self.dim = dim
        self._docs: dict[str, Document] = {}
        self._ids: list[str] = []
        self._matrix: np.ndarray | None = None  # (N, dim) row-normalized
        self._dirty = True
        self.use_faiss = use_faiss
        self._faiss_index = None

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, doc_id: str, text: str, embedding: np.ndarray, meta: dict | None = None) -> None:
        if doc_id in self._docs:
            return
        d = Document(doc_id=doc_id, text=text, embedding=embedding, meta=meta or {})
        self._docs[doc_id] = d
        self._ids.append(doc_id)
        self._dirty = True

    def add_attributed(self, doc: Document) -> None:
        """Insert a Document that already has typed attribute fields populated."""
        if doc.doc_id in self._docs:
            return
        self._docs[doc.doc_id] = doc
        self._ids.append(doc.doc_id)
        self._dirty = True

    def add_many(self, docs: Iterable[Document]) -> None:
        for d in docs:
            if d.doc_id in self._docs:
                continue
            self._docs[d.doc_id] = d
            self._ids.append(d.doc_id)
        self._dirty = True

    def get(self, doc_id: str) -> Document | None:
        return self._docs.get(doc_id)

    def doc_ids(self) -> list[str]:
        return list(self._docs.keys())

    def _rebuild(self) -> None:
        if not self._ids:
            self._matrix = np.zeros((0, self.dim), dtype=np.float32)
            self._dirty = False
            return
        M = np.stack([self._docs[i].embedding for i in self._ids]).astype(np.float32)
        norms = np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
        self._matrix = M / norms
        if self.use_faiss:
            try:
                import faiss

                idx = faiss.IndexFlatIP(self.dim)
                idx.add(self._matrix)
                self._faiss_index = idx
            except Exception:
                self._faiss_index = None
        self._dirty = False

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path) -> None:
        """Persist the ContentDB (docs + typed attributes) to disk via pickle."""
        import pickle
        from pathlib import Path as _Path
        p = _Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump({"dim": self.dim, "docs": self._docs}, f, protocol=4)

    @classmethod
    def load(cls, path) -> "ContentDB":
        """Restore a ContentDB from a file written by save()."""
        import pickle
        from pathlib import Path as _Path
        with open(_Path(path), "rb") as f:
            data = pickle.load(f)
        db = cls(dim=data["dim"])
        db._docs = data["docs"]
        db._ids = list(data["docs"].keys())
        db._dirty = True
        return db

    def search_basic(self, q_emb: np.ndarray, top_k: int = 10) -> list[tuple[Document, float]]:
        """Dense search for baselines — returns Documents with typed attribute fields cleared.

        Baselines (GPTCache, vCache, CacheCraft) only use doc.text and doc.embedding.
        They must call search_basic() instead of search() to keep the attribute layer
        inaccessible, ensuring clean separation between baseline and AttrSC pipelines.
        """
        hits = self.search(q_emb, top_k=top_k)
        stripped = []
        for doc, score in hits:
            bare = Document(
                doc_id=doc.doc_id,
                text=doc.text,
                embedding=doc.embedding,
                meta=doc.meta,
            )
            stripped.append((bare, score))
        return stripped

    def search(self, q_emb: np.ndarray, top_k: int = 10) -> list[tuple[Document, float]]:
        if self._dirty:
            self._rebuild()
        if not self._ids:
            return []
        q = np.asarray(q_emb, dtype=np.float32).reshape(-1)
        q = q / (np.linalg.norm(q) + 1e-9)
        if self.use_faiss and self._faiss_index is not None:
            sims, idx = self._faiss_index.search(q.reshape(1, -1), top_k)
            return [(self._docs[self._ids[i]], float(s)) for s, i in zip(sims[0], idx[0]) if i >= 0]
        sims = self._matrix @ q
        if top_k >= len(sims):
            order = np.argsort(-sims)
        else:
            top = np.argpartition(-sims, top_k)[:top_k]
            order = top[np.argsort(-sims[top])]
        return [(self._docs[self._ids[i]], float(sims[i])) for i in order]
