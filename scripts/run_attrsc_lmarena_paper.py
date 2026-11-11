#!/usr/bin/env python3
"""Entry point for paper-v1 registration, replay, independent scoring and selection."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.lmarena_paper.cli import main

if __name__ == '__main__':
    main()
