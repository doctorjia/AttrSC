"""Low-frequency external GPU telemetry for scheduling probes."""
import json
from pathlib import Path
import subprocess
import time

p=Path(__file__).parent
with (p/'resources.jsonl').open('x') as handle:
    while True:
        state=json.loads((p/'status.json').read_text())
        if state.get('resume'):
            break
        r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw',
                          '--format=csv,noheader,nounits'],capture_output=True,text=True)
        handle.write(json.dumps({'at':time.time(),'phase':state.get('phase'),'round':state.get('round'),
                                 'group':state.get('group'),'gpu':r.stdout.strip()})+'\n')
        handle.flush()
        time.sleep(5)
