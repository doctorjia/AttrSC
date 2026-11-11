#!/usr/bin/env python3
"""Score the exact Terra-pilot sample with local J/J2, serially on one GPU."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.pilot_attrsc_lmarena_paper import measured_child, now
from benchmarks.lmarena_stream.checkpoint import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    dest = args.output.resolve()
    lock = (dest / 'local-judges.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    atomic_json(dest / 'local-judges-supervisor.json', {'pid': os.getpid(), 'started_at_hkt': now()})
    old = ROOT / 'results/attrsc_lmarena_paper_v1/p1_pilot_20261105_v2'
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
           'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
    try:
        for judge in ('primary_judge', 'secondary_judge'):
            source = json.loads((old / 'diagnostics' / f'{judge}-receipt.json').read_text())
            command = source['command']
            command[command.index('--tasks') + 1] = str(dest / 'audit/tasks.jsonl')
            command[command.index('--output') + 1] = str(dest / judge)
            atomic_json(dest / 'local-judges-status.json', {'status': 'RUNNING', 'judge': judge, 'at_hkt': now()})
            receipt = measured_child(command, env, dest / 'local-judge-diagnostics', judge)
            if receipt['exit_code']:
                raise RuntimeError(f'{judge} failed; inspect preserved log/usage before recovery')
        atomic_json(dest / 'local-judges-status.json', {'status': 'COMPLETE', 'at_hkt': now()})
    except BaseException as error:
        atomic_json(dest / 'local-judges-status.json', {'status': 'INCOMPLETE', 'error': str(error), 'at_hkt': now()})
        raise


if __name__ == '__main__':
    main()
