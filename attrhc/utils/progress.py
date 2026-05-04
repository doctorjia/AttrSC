from __future__ import annotations

from typing import Iterable


def iter_with_progress(it: Iterable, desc: str = "", total: int | None = None):
    try:
        from tqdm import tqdm

        return tqdm(it, desc=desc, total=total)
    except Exception:
        return it
