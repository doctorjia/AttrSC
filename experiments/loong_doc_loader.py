"""Load Loong benchmark documents for all three domains.

Three domains use different storage formats:

  financial  /root/Loong/data/doc/financial/report_{code}-{year}-{name}-{title}.txt
             Matched by entity (company) name substring in filename.

  legal      /root/Loong/data/doc/legal/legal.json
             Dict {case_name → {case, sub_case, court, legal_type, number, content}}.
             doc field in JSONL is a list of exact case-name keys.

  paper      /root/Loong/data/doc/paper/{arxiv_id}.md
             doc field in JSONL is a list of exact filenames (e.g. "2402.01739.md").

Public API
----------
  loader = LoongDocLoader(loong_doc_root)
  all_passages = loader.load_all(domain)          # list[tuple[doc_id, text]]
  query_passages = loader.load_entities(entities, domain)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator

log = logging.getLogger(__name__)

DOMAINS = ("financial", "legal", "paper")

_MAX_CHARS = 12_000   # truncate very long documents to keep token cost manageable


def _truncate(text: str) -> str:
    return text[:_MAX_CHARS] if len(text) > _MAX_CHARS else text


class LoongDocLoader:
    """Document loader for the Loong benchmark corpus."""

    def __init__(self, doc_root: str | Path) -> None:
        self._root = Path(doc_root)

        # Lazy-loaded caches
        self._fin_index: dict[str, Path] | None = None   # entity_name → file path
        self._legal_store: dict[str, dict] | None = None  # case_name → record
        self._paper_index: dict[str, Path] | None = None  # filename → file path

    # ── Financial ─────────────────────────────────────────────────────────────

    def _build_fin_index(self) -> dict[str, Path]:
        fin_dir = self._root / "financial"
        index: dict[str, Path] = {}
        for p in fin_dir.glob("*.txt"):
            # filename: report_XXXXXX-YYYY-公司名-标题.txt
            # company name is the 3rd "-" separated segment
            parts = p.stem.split("-")
            if len(parts) >= 3:
                entity = parts[2]
                # Keep longest match when multiple files exist for same entity
                if entity not in index or p.stat().st_size > index[entity].stat().st_size:
                    index[entity] = p
        return index

    def _fin_entity_to_path(self, entity: str) -> Path | None:
        if self._fin_index is None:
            self._fin_index = self._build_fin_index()
        # Exact match first
        if entity in self._fin_index:
            return self._fin_index[entity]
        # Substring fallback (entity is contained in index key or vice versa)
        for key, path in self._fin_index.items():
            if entity in key or key in entity:
                return path
        return None

    # ── Legal ─────────────────────────────────────────────────────────────────

    def _ensure_legal(self) -> dict[str, dict]:
        if self._legal_store is None:
            path = self._root / "legal" / "legal.json"
            with open(path, encoding="utf-8") as f:
                self._legal_store = json.load(f)
        return self._legal_store

    # ── Paper ─────────────────────────────────────────────────────────────────

    def _build_paper_index(self) -> dict[str, Path]:
        paper_dir = self._root / "paper"
        return {p.name: p for p in paper_dir.glob("*.md")}

    def _ensure_paper_index(self) -> dict[str, Path]:
        if self._paper_index is None:
            self._paper_index = self._build_paper_index()
        return self._paper_index

    # ── Public: load specific entities ────────────────────────────────────────

    def load_entities(
        self, entities: list[str], domain: str
    ) -> list[tuple[str, str]]:
        """Return (doc_id, text) pairs for the given entity list.

        doc_id is a stable string identifier used for hit evaluation.
        """
        results: list[tuple[str, str]] = []

        if domain == "financial":
            for entity in entities:
                path = self._fin_entity_to_path(entity)
                if path is None:
                    log.warning("financial doc not found for entity: %s", entity)
                    continue
                text = _truncate(path.read_text(encoding="utf-8", errors="replace"))
                doc_id = f"fin::{path.stem}"
                results.append((doc_id, f"Company: {entity}\n\n{text}"))

        elif domain == "legal":
            store = self._ensure_legal()
            for entity in entities:
                rec = store.get(entity)
                if rec is None:
                    log.warning("legal doc not found for entity: %s", entity[:60])
                    continue
                content = rec.get("content", "")
                meta = f"{rec.get('court','')} {rec.get('legal_type','')} {rec.get('number','')}".strip()
                text = _truncate(f"{meta}\n{content}" if meta else content)
                doc_id = f"legal::{entity[:80]}"
                results.append((doc_id, f"Case: {entity}\n\n{text}"))

        elif domain == "paper":
            idx = self._ensure_paper_index()
            for entity in entities:
                path = idx.get(entity)
                if path is None:
                    log.warning("paper doc not found: %s", entity)
                    continue
                text = _truncate(path.read_text(encoding="utf-8", errors="replace"))
                doc_id = f"paper::{entity}"
                results.append((doc_id, f"Paper: {entity}\n\n{text}"))

        else:
            raise ValueError(f"Unknown domain: {domain!r}")

        return results

    # ── Public: load full domain corpus ───────────────────────────────────────

    def load_all(self, domain: str) -> list[tuple[str, str]]:
        """Return (doc_id, text) for every document in the domain corpus.

        Used to build shared domain indexes for baseline methods.
        """
        results: list[tuple[str, str]] = []

        if domain == "financial":
            if self._fin_index is None:
                self._fin_index = self._build_fin_index()
            for entity, path in self._fin_index.items():
                text = _truncate(path.read_text(encoding="utf-8", errors="replace"))
                results.append((f"fin::{path.stem}", f"Company: {entity}\n\n{text}"))

        elif domain == "legal":
            store = self._ensure_legal()
            for case_name, rec in store.items():
                content = rec.get("content", "")
                meta = f"{rec.get('court','')} {rec.get('legal_type','')} {rec.get('number','')}".strip()
                text = _truncate(f"{meta}\n{content}" if meta else content)
                doc_id = f"legal::{case_name[:80]}"
                results.append((doc_id, f"Case: {case_name}\n\n{text}"))

        elif domain == "paper":
            idx = self._ensure_paper_index()
            for fname, path in idx.items():
                text = _truncate(path.read_text(encoding="utf-8", errors="replace"))
                results.append((f"paper::{fname}", f"Paper: {fname}\n\n{text}"))

        else:
            raise ValueError(f"Unknown domain: {domain!r}")

        log.info("Loaded %d %s documents", len(results), domain)
        return results

    # ── Utility: iterate JSONL and yield per-domain queries ───────────────────

    @staticmethod
    def iter_queries(
        loong_jsonl: str | Path,
        domain: str | None = None,
        level: int | None = None,
    ) -> Iterator[dict]:
        """Yield Loong query records, optionally filtered by domain / level."""
        with open(loong_jsonl, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if domain and rec.get("type") != domain:
                    continue
                if level and rec.get("level") != level:
                    continue
                yield rec
