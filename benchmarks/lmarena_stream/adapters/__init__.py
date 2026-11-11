"""Streaming method factories; native MVR uses its own pinned Python process."""

from .caches import AttrSCOnline, CortexOnline, GenCacheOnline, GPTCacheOnline, KritesOnline
from .vcache import VCacheOnline


METHODS = ("attrsc", "gptcache", "cortex", "krites", "gencache", "vcache")
ALL_METHODS = (*METHODS, "mvr_cache_online")


def make_policy(method, parameters, *, encoder=None, llm=None, decomposer=None,
                training=None, backend_factory=None, device="cuda:0"):
    """Construct fresh adapters from a frozen reference or expanded search config."""
    options = dict(parameters)
    if method == "mvr_cache_online":
        from .mvr import MVRCacheOnline
        return MVRCacheOnline(**options, training=training, backend_factory=backend_factory, device=device)
    if method == "attrsc":
        return AttrSCOnline(encoder, decomposer=decomposer, **options)
    if method == "gptcache":
        return GPTCacheOnline(encoder, **options)
    if method == "cortex":
        return CortexOnline(encoder, judge_llm=llm, **options)
    if method == "krites":
        return KritesOnline(encoder, judge_llm=llm, **options)
    if method == "gencache":
        return GenCacheOnline(encoder, codegen_llm=llm, **options)
    if method == "vcache":
        return VCacheOnline(encoder, **options)
    raise ValueError(f"unsupported streaming method: {method}")
