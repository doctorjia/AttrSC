#!/usr/bin/env python3
"""Prepare or verify paper-v1 inputs; never launch benchmark or judge inference."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.lmarena_paper.data import main

if __name__ == '__main__':
    main()
