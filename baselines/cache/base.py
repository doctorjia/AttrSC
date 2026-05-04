from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    inserts: int = 0
    evictions: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def hit_rate(self) -> float:
        n = self.hits + self.misses
        return self.hits / n if n else 0.0


class CacheBaseline(ABC):
    name: str = "base"

    def __init__(self, capacity: int = 1000) -> None:
        self.capacity = capacity
        self.stats = CacheStats()

    @abstractmethod
    def lookup(self, query: str, q_emb: np.ndarray) -> str | None: ...

    @abstractmethod
    def insert(self, query: str, q_emb: np.ndarray, answer: str) -> None: ...

    def feedback(self, query: str, ok: bool) -> None:  # default no-op
        pass
