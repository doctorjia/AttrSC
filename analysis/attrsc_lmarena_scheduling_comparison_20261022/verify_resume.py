"""Verify official progress, immutable old log prefixes and operational settings."""
import hashlib
import json
import os
from pathlib import Path
import time

p=Path(__file__).resolve().parent
formal=p.parents[1]/'results/attrsc_lmarena_streaming_v2/p5_formal'
saved=json.loads((p/'preserved.json').read_text())
sizes=json.loads((p/'preserved-file-sizes.json').read_text())
deadline=time.monotonic()+300
while True:
    queue=json.loads((formal/'queue.json').read_text())
    progress={job:json.loads((formal/'runs'/job/'status.json').read_text()) for job in saved}
    healthy=all(queue['jobs'][j]['status']=='running' and v['status']=='running'
                and v.get('requests',0)>saved[j]['cursor'] for j,v in progress.items())
    if healthy:
        break
    if time.monotonic()>deadline:
        raise TimeoutError('Not all seven official jobs advanced after resumption: '+str(progress))
    time.sleep(2)

prefixes={}
for job,state in saved.items():
    checks={}
    for name,key in [('events.jsonl','events_sha256'),('billing.jsonl','billing_sha256')]:
        with (formal/'runs'/job/name).open('rb') as handle:
            value=hashlib.sha256(handle.read(sizes[job][name])).hexdigest()
        assert value==state[key],(job,name,'official original prefix changed')
        checks[name]=True
    prefixes[job]=checks
before=json.loads((p/'before-queue.json').read_text())
campaign=json.loads((formal/'campaign.json').read_text())
retry={}
for job in saved:
    old=before['jobs'][job];new=queue['jobs'][job]
    a=old.get('retry_limit',campaign['max_attempts'])-old['attempts']
    b=new.get('retry_limit',campaign['max_attempts'])-new['attempts']
    assert a==b,(job,'retry allowance changed',a,b)
    retry[job]={'before':a,'after':b}
for name in ['campaign.json','control.json']:
    assert (p/('before-'+name)).read_bytes()==(formal/name).read_bytes(),name+' changed'
result={'at':time.time(),'all_seven_jobs_running_and_advanced':True,
        'all_original_event_and_billing_prefixes_unchanged':True,
        'campaign_and_control_byte_identical_to_before':True,'prefixes':prefixes,'retry_allowance':retry,
        'progress':{j:{'preserved_cursor':saved[j]['cursor'],'current_requests':v['requests'],
                       'pid':queue['jobs'][j]['pid']} for j,v in progress.items()}}
(p/'resume-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('prefixes','retry_allowance')},indent=2))
