"""ChunkCache — canonical chunk ordering + vLLM KV-cache warm-up.

Cache-Craft (SIGMOD 2025) reuses KV-cache states across queries by:
1. Ordering retrieved chunks in a canonical (deterministic) sequence so
   that different queries sharing chunks have a common prefix.
2. Pre-computing KV states for all corpus chunks at startup.

We approximate this with vLLM's built-in prefix-caching:
- Canonical order = sort chunks by MD5(text) → shared prefixes across queries.
- Warm-up = send every document to vLLM as a dummy completion so the KV
  blocks are cached before the timed evaluation phase.
"""

from __future__ import annotations

import hashlib
import logging
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .llm_backend import VLLMBackend
    from attrhc.retrieval.content_db import Document

log = logging.getLogger(__name__)

# System prompt used during warm-up and generation (must match exactly so the
# KV-cached prefix is reused).
SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question using only the provided context."
)


def _chunk_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8", errors="replace")).hexdigest()


class ChunkCache:
    """Wraps chunk retrieval with canonical ordering and warm-up."""

    # ── ordering ───────────────────────────────────────────────────────────────

    def sort_chunks(self, chunks: list["Document"]) -> list["Document"]:
        """Return chunks sorted by MD5(text) for canonical prefix alignment."""
        return sorted(chunks, key=lambda d: _chunk_hash(d.text))

    # ── warm-up ────────────────────────────────────────────────────────────────

    def warmup(
        self,
        all_docs: list["Document"],
        backend: "VLLMBackend",
        batch_size: int = 8,
        warmup_question: str = "What does this context describe?",
    ) -> int:
        """Send groups of docs to vLLM in the SAME prompt format used during
        generation, so the cached KV blocks are reusable at inference time.

        vLLM prefix-caching works on exact token-prefix matches.  Sending
        single-doc prompts with a different suffix ("Summarise…") creates
        blocks whose token sequences diverge from the real generation prompts
        (which concatenate multiple chunks).  Instead we send batches of
        `batch_size` docs with the canonical sort order and the real prompt
        template, triggering caching for the system-prompt + first-chunk prefix
        that is shared across all queries that retrieve the same leading chunk.

        max_new_tokens=1 keeps decode cost minimal; only the prefill KV blocks
        matter for warming the cache.

        Returns the number of batches (prompts) successfully sent.
        """
        # Sort all_docs canonically so warmup order matches inference order.
        sorted_docs = self.sort_chunks(all_docs)

        warmed = 0
        t0 = time.time()
        for i in range(0, len(sorted_docs), batch_size):
            group = sorted_docs[i : i + batch_size]
            context = "\n\n".join(d.text for d in group)
            # Use the EXACT same prompt template as CacheCraftRAGPipeline.run()
            prompt = (
                f"Context:\n{context}\n\nQuestion: {warmup_question}"
                "\n\nAnswer in one concise sentence."
            )
            try:
                backend.generate(prompt=prompt, system=SYSTEM_PROMPT, max_new_tokens=1)
                warmed += 1
            except Exception as exc:
                log.debug("warmup failed for batch %d: %s", i // batch_size, exc)

            if warmed % 10 == 0:
                log.info(
                    "Warmup: %d/%d batches (%.0fs elapsed)",
                    warmed,
                    (len(sorted_docs) + batch_size - 1) // batch_size,
                    time.time() - t0,
                )

        log.info("Warmup complete: %d batches in %.1fs", warmed, time.time() - t0)
        return warmed
