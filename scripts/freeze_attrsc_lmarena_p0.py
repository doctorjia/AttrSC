#!/usr/bin/env python3
"""Freeze existing implementation, environment and historical runs; no inference."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.lmarena_paper.freeze import main

if __name__ == '__main__':
    main()
