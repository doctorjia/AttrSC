#!/usr/bin/env python3
"""Prepare or verify AnswerReuse-Arena Streaming v2 P1 artifacts (no model execution)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.lmarena_stream.data import prepare_bundle, verify_bundle  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="create a new reference-only bundle; never overwrite")
    prepare.add_argument("--source-dir", type=Path, default=REPO_ROOT / "data/AnswerReuse-Arena")
    prepare.add_argument("--protocol", type=Path, default=REPO_ROOT / "configs/attrsc_lmarena_streaming_v2.json")
    default_output = REPO_ROOT / "results/attrsc_lmarena_streaming_v2/shared"
    prepare.add_argument("--output-dir", type=Path, default=default_output)
    verify = commands.add_parser("verify", help="recheck original sources and all shared sequences")
    verify.add_argument("--bundle-dir", type=Path, default=default_output)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_bundle(args.source_dir, args.protocol, args.output_dir)
    else:
        result = verify_bundle(args.bundle_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
