"""JSONL uses LF record boundaries, including when strings contain U+2028."""
import json
from pathlib import Path


def read_jsonl(path):
    with Path(path).open(encoding='utf-8', newline='\n') as handle:
        return [json.loads(line) for line in handle]
