"""Entry budgets for the bounded paper experiment.

Preserve the eviction algorithm of the cache actually used by each adapter.
Filtered GPTCache shares the AttrSC store. The synchronous vCache and MVR
adapters previously had no replacement rule, so use the requested LRU fallback.
LRU accesses include the selected nearest-neighbor candidate, as in vCache.
"""

CAPACITY = 1000
EVICTION_POLICIES = {
    "gptcache": "fifo",
    "filtered_gptcache": "lookup_aligned",
    "gencache": "fifo",
    "cortex": "fifo",
    "krites": "fifo",
    "vcache": "lru",
    "mvr_cache_online": "lru",
    "attrsc": "lookup_aligned",
}


def bounded_parameters(parameters):
    result = {"capacity": CAPACITY, **parameters}
    if type(result["capacity"]) is not int or result["capacity"] < 1:
        raise ValueError("paper cache capacity must be a positive integer")
    return result
