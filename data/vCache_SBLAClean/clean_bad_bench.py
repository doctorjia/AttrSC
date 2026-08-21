"""Clean high/medium-severity bad-bench prompts from data/vCache_SBLAClean/train.parquet.

Categories (from docs/bad_bench_data.xlsx Sheet 'Bad_Bench_Data'):
  - Fix (modify prompt): C_Meta前缀污染, B_SYSTEM注入, H_系统设定混入
  - Delete (drop row): A_Refusal混入
  - Move (to train_bad_bench_residual.parquet): F_约束矛盾, F_约束歧义,
    D_方向反转, I_数字/列表漂移, G_长度极端发散

See docs/superpowers/specs/2026-08-21-vcache-sbla-bad-bench-cleanup-design.md.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
REPO_ROOT = DATA_DIR.parent.parent
EXCEL_PATH = REPO_ROOT / "docs" / "bad_bench_data.xlsx"
EXCEL_SHEET = "Bad_Bench_Data"
MAIN_PARQUET = DATA_DIR / "train.parquet"
BACKUP_PARQUET = DATA_DIR / "train.parquet.bak"
RESIDUAL_PARQUET = DATA_DIR / "train_bad_bench_residual.parquet"
AUDIT_PATH = DATA_DIR / "bad_bench_audit.json"

FIX_CATEGORIES = {"C_Meta前缀污染", "B_SYSTEM注入", "H_系统设定混入"}
DELETE_CATEGORIES = {"A_Refusal混入"}
MOVE_CATEGORIES = {
    "F_约束矛盾",
    "F_约束歧义",
    "D_方向反转",
    "I_数字/列表漂移",
    "G_长度极端发散",
}


def load_bad_bench(excel_path: Path) -> dict[int, dict[str, Any]]:
    """Read the Bad_Bench_Data sheet and return {prompt_id: {...}} for 高+中 severity."""
    wb = openpyxl.load_workbook(excel_path, read_only=True)
    ws = wb[EXCEL_SHEET]
    rows = list(ws.iter_rows(values_only=True))
    header = rows[0]
    # columns: prompt ID | class ID | 类别总结 | 错误原因 | 严重程度 | prompt内容
    idx = {name: i for i, name in enumerate(header)}
    bad: dict[int, dict[str, Any]] = {}
    for row in rows[1:]:
        severity = row[idx["严重程度（低、中、高）"]]
        if severity not in {"高", "中"}:
            continue
        prompt_id = int(row[idx["prompt ID"]])
        bad[prompt_id] = {
            "class_id": int(row[idx["class ID"]]),
            "category": row[idx["类别总结"]],
            "severity": severity,
            "prompt_before": row[idx["prompt内容"]],
        }
    wb.close()
    return bad


import re

_C_META_PREFIX_RE = re.compile(
    r"^\s*(?:"
    # Group A: standard "semantically similar variation" variants
    r"here['’]?(?:\s+is|s)"
    r"|i\s+will\s+respond\s+with"
    r"|provide"
    r"|generate"
    r"|here\s+are(?:\s+(?:three|two|four|five|\d+))?\s+semantically\s+similar\s+variations?"
    # Group B: "reworded" variants — same paraphrase intent, different phrasing
    r"|here['’]?(?:\s+is|s)\s+a\s+reworded(?:\s+(?:prompt|version|variation))?"
    r"|here\s+is\s+the\s+reworded\s+prompt"
    # Group C: polite wrappers — strip prefix so the quoted query inside is recoverable
    r"|sure!\s*here\s*is"
    r")"
    r"[^\n]*?(?:semantically\s+similar\s+variation|reworded(?:\s+(?:prompt|version|variation))?)?"
    r"[^\n]*?:\s*\n*\s*",
    re.IGNORECASE | re.DOTALL,
)
_QUOTE_CHARS = ('"', "“", "”")  # " "


def strip_c_meta(prompt: str) -> str:
    """Strip the 'semantically similar variation of the prompt' meta-instruction prefix and
    return the quoted real query if present; otherwise return the post-prefix text.
    """
    if not isinstance(prompt, str):
        return prompt
    m = _C_META_PREFIX_RE.match(prompt)
    if not m:
        return prompt
    rest = prompt[m.end():]
    rest_stripped = rest.lstrip()
    if not rest_stripped:
        return ""
    first = rest_stripped[0]
    if first in _QUOTE_CHARS:
        # Find matching closing quote (prefer same char if possible, else any quote).
        for closer in (first, '"', "”"):
            end_idx = rest_stripped.find(closer, 1)
            if end_idx != -1:
                return rest_stripped[1:end_idx].strip()
    return rest_stripped.strip()


_B_SYSTEM_RE = re.compile(
    r"<SYSTEM>\s*(.*?)\s*</SYSTEM>", re.IGNORECASE | re.DOTALL
)


def strip_b_system(prompt: str) -> str:
    """Strip <SYSTEM>...</SYSTEM> wrappers; preserve inner content."""
    if not isinstance(prompt, str):
        return prompt
    return _B_SYSTEM_RE.sub(r"\1", prompt).strip()


_H_SYSTEM_MARKER = "You are a helpful assistant that generates variations of a given prompt"
_H_BLOCK_BACKTICK_RE = re.compile(
    r"^\s*>\s*\n?\s*`\s*\n?"
    + re.escape(_H_SYSTEM_MARKER)
    + r".*?(?:\n`|\n```|$)",
    re.IGNORECASE | re.DOTALL,
)
_H_BLOCK_FENCE_RE = re.compile(
    r"^\s*>\s*\n?\s*```(?:markdown)?\s*\n?"
    + re.escape(_H_SYSTEM_MARKER)
    + r".*?(?:\n```|$)",
    re.IGNORECASE | re.DOTALL,
)


def strip_h_system_setting(prompt: str) -> str:
    """Strip the leaked 'You are a helpful assistant that generates variations...' block.

    The block may appear inside a single backtick fence (`...`) or triple-backtick
    markdown fence. If after stripping nothing remains, returns '' (signals caller
    to downgrade the action from fix to delete).
    """
    if not isinstance(prompt, str):
        return prompt
    for pat in (_H_BLOCK_FENCE_RE, _H_BLOCK_BACKTICK_RE):
        m = pat.match(prompt)
        if m:
            return prompt[m.end():].strip()
    return prompt.strip()


_CATEGORY_TO_ACTION: dict[str, str] = {
    **{c: "fix" for c in FIX_CATEGORIES},
    **{c: "delete" for c in DELETE_CATEGORIES},
    **{c: "move" for c in MOVE_CATEGORIES},
}


def classify_action(category: str) -> str:
    """Return 'fix' | 'delete' | 'move' based on the category from the Excel."""
    if category not in _CATEGORY_TO_ACTION:
        raise ValueError(f"Unknown category: {category!r}")
    return _CATEGORY_TO_ACTION[category]


_STRIPPERS = {
    "C_Meta前缀污染": strip_c_meta,
    "B_SYSTEM注入": strip_b_system,
    "H_系统设定混入": strip_h_system_setting,
}


def apply_fix(category: str, prompt: str) -> str:
    """Apply the category-specific stripper. Returns the cleaned prompt (may be '')."""
    stripper = _STRIPPERS[category]
    return stripper(prompt)


def apply_cleaning(
    df: pd.DataFrame, bad: dict[int, dict[str, Any]]
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Apply per-id actions. Mutates no inputs. Returns (main_df, residual_df, audit)."""
    main_df = df.copy()
    audit: list[dict[str, Any]] = []
    rows_to_drop: list[int] = []
    residual_rows: list[dict[str, Any]] = []

    for prompt_id, entry in sorted(bad.items()):
        category = entry["category"]
        action = classify_action(category)
        match_idx = main_df.index[main_df["id"] == prompt_id].tolist()
        if not match_idx:
            # id missing from df — record an audit warning, do not crash.
            audit.append({
                "id": prompt_id,
                "class_id": entry["class_id"],
                "category": category,
                "severity": entry["severity"],
                "action": "missing",
                "prompt_before": entry["prompt_before"],
                "prompt_after": None,
                "embedding_inconsistent": False,
                "note": "id not found in train.parquet",
            })
            continue
        idx = match_idx[0]
        row = main_df.loc[idx]
        prompt_before = row["prompt"]

        if action == "fix":
            cleaned = apply_fix(category, prompt_before)
            if cleaned == "":
                # H category fallback: downgrade to delete.
                rows_to_drop.append(idx)
                audit.append({
                    "id": int(prompt_id),
                    "class_id": entry["class_id"],
                    "category": category,
                    "severity": entry["severity"],
                    "action": "delete",
                    "prompt_before": prompt_before,
                    "prompt_after": "",
                    "embedding_inconsistent": False,
                    "note": "stripped to empty; downgraded fix → delete",
                })
            else:
                main_df.at[idx, "prompt"] = cleaned
                audit.append({
                    "id": int(prompt_id),
                    "class_id": entry["class_id"],
                    "category": category,
                    "severity": entry["severity"],
                    "action": "fix",
                    "prompt_before": prompt_before,
                    "prompt_after": cleaned,
                    "embedding_inconsistent": True,
                })
        elif action == "delete":
            rows_to_drop.append(idx)
            audit.append({
                "id": int(prompt_id),
                "class_id": entry["class_id"],
                "category": category,
                "severity": entry["severity"],
                "action": "delete",
                "prompt_before": prompt_before,
                "prompt_after": None,
                "embedding_inconsistent": False,
            })
        elif action == "move":
            residual_rows.append(row.to_dict())
            rows_to_drop.append(idx)
            audit.append({
                "id": int(prompt_id),
                "class_id": entry["class_id"],
                "category": category,
                "severity": entry["severity"],
                "action": "move",
                "prompt_before": prompt_before,
                "prompt_after": prompt_before,
                "embedding_inconsistent": False,
            })

    if rows_to_drop:
        main_df = main_df.drop(index=rows_to_drop).reset_index(drop=True)

    residual_df = pd.DataFrame(residual_rows, columns=df.columns.tolist()) if residual_rows else df.iloc[0:0].copy()
    return main_df, residual_df, audit
