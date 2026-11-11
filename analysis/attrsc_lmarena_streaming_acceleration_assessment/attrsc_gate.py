"""Read-only timing of AttrSC's gate, decomposition and candidate cosine scan."""
import hashlib
import json
from pathlib import Path
import sys
import time
import statistics
import numpy as np
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from benchmarks.lmarena_stream.checkpoint import Codec
from attrsc.cache.attrsc import AttrSC
from attrsc.decompose.rule_based import RuleBasedDecomposer

def member(node,key):
    return next(v for k,v in node['items'] if k==key)

p=ROOT/'results/attrsc_lmarena_streaming_v2/p5_formal'
c=json.loads((p/'campaign.json').read_text())
j=next(j for j in c['jobs'] if j['method']=='attrsc' and j['reference'] and j['seed']==42)
d=p/'runs'/j['id']/'checkpoints'
g=d/json.loads((d/'current.json').read_text())['generation']
codec=Codec(g)
try:
    raw=json.loads((g/'state.json').read_text())
    pol=member(raw,'policy')
    state=codec.decode(member(pol,'cache'))
    cache_vectors=codec.decode(member(member(pol,'encoder'),'cache'))
finally:
    codec.close()
cache=AttrSC(max_capacity=float('inf'),missing_attribute_policy='compatible',gate_profile='typed')
cache.__dict__.update(state)
decomposer=RuleBasedDecomposer()
samples=list(cache_vectors.items())[-5:]
result=[]
for text,vec in samples:
    start=time.perf_counter(); decomposition=decomposer(text);ner=time.perf_counter()-start
    start=time.perf_counter()
    candidates=[e for e in cache.entries.values() if cache._passes_hard_gate(e,decomposition.sub_goals,
        test_content_tokens=decomposition.content_tokens,noun_overlap_threshold=.25,enabled_checks=None)]
    gate=time.perf_counter()-start
    start=time.perf_counter()
    q=vec/(np.linalg.norm(vec)+1e-9)
    original=[float(np.dot(e.query_embedding/(np.linalg.norm(e.query_embedding)+1e-9),q)) for e in candidates]
    cosine=time.perf_counter()-start
    if candidates:
        matrix=np.stack([e.query_embedding for e in candidates]);matrix/=np.linalg.norm(matrix,axis=1,keepdims=True)+1e-9
        start=time.perf_counter();fast=matrix@q;fast_seconds=time.perf_counter()-start
        delta=float(np.max(np.abs(fast-original)))
    else:
        fast_seconds=0;delta=0
    result.append({'text_sha256':hashlib.sha256(text.encode()).hexdigest(),'entries':len(cache.entries),
        'candidates':len(candidates),'decomposition_seconds':ner,'gate_seconds':gate,
        'scalar_cosine_seconds':cosine,'matrix_cosine_seconds_excluding_matrix_creation':fast_seconds,
        'max_cosine_delta':delta})
    print(result[-1],flush=True)
out=Path(__file__).parent/'attrsc_gate.json'
out.write_text(json.dumps(result,indent=2)+'\n')
