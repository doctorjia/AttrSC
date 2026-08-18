"""Forbidden-imports enforcement.

This test enforces the design-doc Appendix B forbidden-imports list:

* No file outside ``deprecated/`` may import from ``attrhc``, ``data_pipeline``,
  or ``baselines``.
* No file outside ``deprecated/`` and outside the lifted ``attrsc/`` package
  may reference symbols that were tied to the legacy RAG surface
  (``ContentDB``, ``AttrRetriever``, ``DenseRetriever``, ``AttributeIndex``,
  ``GeoCoordLookup``, ``DocEnricher``, ``doc_skyline_cache``,
  ``DocumentSkylineCache``, ``SkylineRetriever``, ``typed_submodular``,
  ``geo_lookup``). The lifted ``attrsc/`` modules may legitimately mention
  these symbols in their docstrings / comments (they describe what was
  removed); we only enforce the symbol ban on user-facing active code
  (tests, examples, configs).
* No active shell script or YAML config may invoke ``experiments.exp_*``,
  reference the legacy ``content_db.pkl`` artifact, or otherwise point at
  the legacy ``deprecated/(experiments|data_pipeline|baselines|attrhc)/``
  tree.

Scope:
  * Active code (must not import forbidden packages): ``attrsc/``,
    ``tests/``, ``examples/``, ``configs/``.
  * Bare-symbol check (must not mention forbidden symbols in non-docstring
    code): ``tests/``, ``examples/``, ``configs/``.
  * Shell/YAML check (must not mention forbidden shell/YAML patterns in
    non-comment lines): ``tests/``, ``examples/``, ``configs/``, ``attrsc/``,
    ``scripts/``.

Exclusions:
  * ``deprecated/`` — historical surface, kept for archival access.
  * ``tests/test_no_legacy_imports.py`` — the enforcement regex itself.
  * ``tests/test_answer_signature.py`` and ``tests/test_synthetic_qa.py``
    — legacy shims that are ``pytest.mark.skip``-ed and reference the
    legacy modules in their skip reason / archival scaffolding.
  * Comments and string literals are stripped before the bare-symbol
    check, so docstrings describing the refactor are not flagged.
"""
from __future__ import annotations

import io
import pathlib
import re
import tokenize

# Active code paths — these MUST NOT import forbidden packages
# (attrhc, data_pipeline, baselines) and MUST NOT mention forbidden
# symbols outside docstrings/comments. Shell / YAML scanning also
# covers ``scripts/`` so any newly added runner that re-introduces
# ``experiments.exp_*`` or ``content_db.pkl`` is caught.
ACTIVE_DIRS = (
    "tests/",
    "examples/",
    "configs/",
    "attrsc/",
    "scripts/",
)

# Files excluded from both checks.
EXCLUDE_FILES = {
    "tests/test_no_legacy_imports.py",
    "tests/test_answer_signature.py",
    "tests/test_synthetic_qa.py",
}

FORBIDDEN_IMPORTS = re.compile(
    r"\b("
    r"from attrhc\.|"
    r"from data_pipeline|"
    r"from \.baselines|"
    r"from baselines|"
    r"import attrhc|"
    r"import data_pipeline|"
    r"import baselines"
    r")\b"
)

FORBIDDEN_SYMBOLS = re.compile(
    r"\b("
    r"ContentDB|AttrRetriever|DenseRetriever|AttributeIndex|"
    r"GeoCoordLookup|DocEnricher|doc_skyline_cache|DocumentSkylineCache|"
    r"SkylineRetriever|typed_submodular|geo_lookup"
    r")\b"
)

# Patterns specific to shell / YAML configs: catch legacy module references
# that don't surface as Python imports (e.g. ``python -m experiments.exp_*``,
# paths to ``content_db.pkl``, or direct references into the
# ``deprecated/`` archival tree).
#
# Note: ``experiments.exp_`` intentionally has no trailing ``\b`` because
# ``_`` is a word character and is followed by more identifier characters
# (e.g. ``exp_v7_main``); the trailing slash on the ``deprecated/(...)/``
# arm provides its own boundary.
SHELL_YAML_FORBIDDEN = re.compile(
    r"(?:"
    r"\bcontent_db\.pkl\b|"
    r"\bexperiments\.exp_|"
    r"deprecated/(?:experiments|data_pipeline|baselines|attrhc)/"
    r")"
)


def _strip_comments_and_docstrings(source: str) -> str:
    """Return ``source`` with comments and string literals blanked out."""
    out = source.splitlines(keepends=True)
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    except (tokenize.TokenizeError, IndentationError):
        return source
    for tok in tokens:
        if tok.type in (tokenize.COMMENT, tokenize.STRING):
            start_line, start_col = tok.start
            end_line, end_col = tok.end
            for line_no in range(start_line, end_line + 1):
                if line_no - 1 >= len(out):
                    continue
                if line_no == start_line:
                    col_s = start_col
                else:
                    col_s = 0
                if line_no == end_line:
                    col_e = end_col
                else:
                    col_e = len(out[line_no - 1])
                out[line_no - 1] = (
                    out[line_no - 1][:col_s]
                    + (" " * max(0, col_e - col_s))
                    + out[line_no - 1][col_e:]
                )
    return "".join(out)


def _strip_shell_or_yaml_comments(source: str) -> str:
    """Return ``source`` with shell / YAML comment lines blanked out.

    Both shell and YAML use ``#`` for line comments.  We treat full-line
    comments as noise (blanked) and preserve inline content so that e.g.
    ``CMD=foo  # inline note`` still keeps ``CMD=foo`` for inspection.
    """
    out = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("#"):
            out.append("")
        else:
            out.append(line)
    return "\n".join(out)


def test_no_legacy_imports_outside_deprecated():
    root = pathlib.Path(__file__).resolve().parents[1]
    import_offenders = []
    symbol_offenders = []
    shell_yaml_offenders = []

    for pattern in ("*.py", "*.sh", "*.yaml"):
        for p in root.rglob(pattern):
            rel = str(p.relative_to(root))
            if rel.startswith(("deprecated/", ".git/")) or "__pycache__" in rel:
                continue
            if rel in EXCLUDE_FILES:
                continue
            if not any(rel.startswith(d) for d in ACTIVE_DIRS):
                continue

            raw = p.read_text(encoding="utf-8", errors="ignore")

            if pattern == "*.py":
                # 1. Forbidden imports: check the raw source so even commented-out
                # `from attrhc.X import Y` lines are caught.  Skip the bare-symbol
                # check inside attrsc/ — lifted modules may name the removed
                # symbols in their docstrings.
                if FORBIDDEN_IMPORTS.search(raw):
                    import_offenders.append(rel)
                    continue

                # 2. Forbidden bare symbols outside attrsc/: only the parts of the
                # source that are not comments / docstrings are inspected.
                if not rel.startswith("attrsc/"):
                    stripped = _strip_comments_and_docstrings(raw)
                    if FORBIDDEN_SYMBOLS.search(stripped):
                        symbol_offenders.append(rel)
            else:
                # Shell / YAML: strip line-comments first, then enforce both the
                # legacy symbol ban (ContentDB, AttrRetriever, ...) and the
                # shell-specific pattern ban (content_db.pkl, experiments.exp_*,
                # direct references into the deprecated/ archival tree).
                stripped = _strip_shell_or_yaml_comments(raw)
                if FORBIDDEN_SYMBOLS.search(stripped) or SHELL_YAML_FORBIDDEN.search(stripped):
                    shell_yaml_offenders.append(rel)

    problems = []
    if import_offenders:
        problems.append(f"forbidden imports in: {import_offenders}")
    if symbol_offenders:
        problems.append(f"forbidden symbol references in: {symbol_offenders}")
    if shell_yaml_offenders:
        problems.append(f"forbidden shell/yaml references in: {shell_yaml_offenders}")
    assert not problems, "; ".join(problems)