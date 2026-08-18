"""AttrSC CLI smoke entry point: ``python -m attrsc --query "..."``.

Usage:

    python -m attrsc --query "What is the capital of France?"
    python -m attrsc --query "..." --cache-path my_cache.json --llm hash_echo

The CLI wires up a deterministic LLM (HashEchoLLM by default) and a
JSON-backed cache, runs the three-step pipeline on the supplied query,
and prints ``answer`` + ``cache_hit`` to stdout.  Intended as the
end-to-end smoke entry documented in section 8.3 of the design spec.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from attrsc.llm import base as llm_base
from attrsc.persistence import JSONStore
from attrsc.pipeline import AttrSCPipeline


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="attrsc",
        description="AttrSC CLI: decompose -> cache -> (hit: compose) | (miss: LLM)",
    )
    p.add_argument("--query", type=str, required=True, help="the input query string")
    p.add_argument(
        "--cache-path",
        type=Path,
        default=Path("attrsc_cache.json"),
        help="JSON cache file",
    )
    p.add_argument(
        "--llm",
        type=str,
        default="hash_echo",
        choices=["hash_echo", "mock"],
        help="deterministic LLM backend",
    )
    args = p.parse_args(argv)

    if args.llm == "hash_echo":
        llm = llm_base.HashEchoLLM()
    else:
        llm = llm_base.MockLLM()

    store = JSONStore(args.cache_path)
    pipeline = AttrSCPipeline(llm=llm, cache_store=store)

    result = pipeline.run(args.query)
    print(f"answer: {result.answer}")
    print(f"cache_hit: {result.cache_hit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())