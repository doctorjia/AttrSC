"""Cache baselines for Exp2 (PDF slide 24).

All baselines share the protocol:
    class CacheBaseline:
        capacity: int
        def lookup(query: str, q_emb: np.ndarray) -> Optional[str]
        def insert(query: str, q_emb: np.ndarray, answer: str) -> None
        def stats() -> dict
"""

from .base import CacheBaseline, CacheStats
from .lru import LRUCache
from .lfu import LFUCache
from .fifo import FIFOCache
from .semantic import SemanticCache
from .fifo_div import DiverseFIFOCache
from .proximity import ProximityCache

__all__ = [
    "CacheBaseline",
    "CacheStats",
    "LRUCache",
    "LFUCache",
    "FIFOCache",
    "SemanticCache",
    "DiverseFIFOCache",
    "ProximityCache",
]
