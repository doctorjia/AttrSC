"""Offline synthetic QA generation for AttrHC cache warmup.

For each enriched document in ContentDB, prompts an LLM to produce
n_questions (question, answer) pairs whose answers are contained in
the document text. Each pair is decomposed and inserted into AttrHC.
"""

from __future__ import annotations

import json
import logging
import re

log = logging.getLogger(__name__)

SYNTHETIC_QA_PROMPT = (
    "You are given a document. Generate {n} factual questions whose answers can be "
    "found **verbatim or paraphrased** in the document. For each question also provide "
    "a short exact answer.\n\n"
    "Document:\n{text}\n\n"
    "Respond with a JSON list of objects: "
    '[{{"question": "...", "answer": "..."}}]\n'
    "Only output the JSON, no other text."
)


def generate_synthetic_qa(
    doc,
    llm,
    n_questions: int = 3,
) -> list[tuple[str, str]]:
    """Return list of (question, answer) pairs extracted from the document via LLM."""
    prompt = SYNTHETIC_QA_PROMPT.format(n=n_questions, text=doc.text[:3000])
    resp = llm.generate(prompt)
    raw = resp.text.strip()
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        return []
    try:
        items = json.loads(m.group())
        return [
            (it["question"], it["answer"])
            for it in items
            if "question" in it and "answer" in it
        ]
    except Exception:
        return []


def warmup_cache_from_db(
    db,
    cache,
    decomposer,
    text_enc,
    llm,
    n_questions_per_doc: int = 3,
    max_docs: int | None = None,
) -> int:
    """Generate synthetic QA from enriched docs and insert into AttrHC cache.

    Returns the number of entries successfully inserted.
    """
    import numpy as np
    from ..cache.entry import CacheEntry, AttrPayload
    from ..decompose.schema import (
        AttrType,
        EntitySubGoal,
        GeoSubGoal,
        NumericSubGoal,
        TimeSubGoal,
    )

    doc_ids = db.doc_ids()
    if max_docs is not None:
        doc_ids = doc_ids[:max_docs]

    inserted = 0
    for did in doc_ids:
        doc = db.get(did)
        if doc is None:
            continue
        try:
            pairs = generate_synthetic_qa(doc, llm, n_questions=n_questions_per_doc)
        except Exception as e:
            log.warning("synthetic QA failed for %s: %s", did, e)
            continue

        for question, answer in pairs:
            try:
                decomp = decomposer(question)
                q_emb = text_enc.encode([question])[0].astype("float32")
                entry = CacheEntry(
                    query=question,
                    answer=answer,
                    query_embedding=q_emb,
                    evidence_ids=[did],
                    confidence=0.9,
                )
                for g in decomp.sub_goals:
                    if isinstance(g, EntitySubGoal) and g.value:
                        entry.add_attribute(
                            AttrType.ENTITY,
                            AttrPayload(
                                value=g.value,
                                embedding=np.zeros(1, dtype=np.float32),
                                raw_text=str(g.value),
                            ),
                        )
                    elif isinstance(g, TimeSubGoal):
                        entry.add_attribute(
                            AttrType.TIME,
                            AttrPayload(
                                value=(g.start, g.end),
                                embedding=np.zeros(1, dtype=np.float32),
                                raw_text=f"{g.start}..{g.end}",
                            ),
                        )
                    elif isinstance(g, NumericSubGoal) and g.value is not None:
                        entry.add_attribute(
                            AttrType.NUMERIC,
                            AttrPayload(
                                value=g.value,
                                embedding=np.zeros(1, dtype=np.float32),
                                raw_text=str(g.value),
                            ),
                        )
                    elif isinstance(g, GeoSubGoal) and g.name:
                        entry.add_attribute(
                            AttrType.GEO,
                            AttrPayload(
                                value=g.name,
                                embedding=np.zeros(1, dtype=np.float32),
                                raw_text=g.name,
                            ),
                        )
                cache.insert(entry)
                inserted += 1
            except Exception as e:
                log.warning("warmup entry failed for %s: %s", did, e)

    log.info(
        "warmup_cache_from_db: %d entries inserted from %d docs",
        inserted,
        len(doc_ids),
    )
    return inserted
