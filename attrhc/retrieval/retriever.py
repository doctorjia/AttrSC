"""Dense retriever over a ContentDB (PDF slide 20).

Two helpers:
- DenseRetriever.retrieve(query) — pure dense top-k over query embedding
- DenseRetriever.retrieve_with_seed(query, seed_ids) — return seed evidence
  first (preserving order), then dense top-k union, deduped, capped at top_k
"""

from __future__ import annotations

import numpy as np

from ..encoders.text_encoder import TextEncoder
from .content_db import ContentDB, Document


class DenseRetriever:
    def __init__(self, db: ContentDB, encoder: TextEncoder) -> None:
        self.db = db
        self.encoder = encoder

    def encode(self, query: str) -> np.ndarray:
        return self.encoder.encode([query])[0]

    def retrieve(self, query: str, top_k: int = 10) -> list[tuple[Document, float]]:
        q = self.encode(query)
        return self.db.search_basic(q, top_k=top_k)

    def retrieve_with_seed(
        self, query: str, seed_ids: list[str], top_k: int = 10
    ) -> list[tuple[Document, float]]:
        seen: set[str] = set()
        out: list[tuple[Document, float]] = []
        for sid in seed_ids:
            doc = self.db.get(sid)
            if doc is not None and sid not in seen:
                bare = Document(doc_id=doc.doc_id, text=doc.text,
                                embedding=doc.embedding, meta=doc.meta)
                out.append((bare, 1.0))
                seen.add(sid)
            if len(out) >= top_k:
                return out
        for d, s in self.retrieve(query, top_k=top_k):
            if d.doc_id in seen:
                continue
            out.append((d, s))
            seen.add(d.doc_id)
            if len(out) >= top_k:
                break
        return out
