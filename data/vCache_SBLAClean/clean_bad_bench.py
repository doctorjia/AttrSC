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
