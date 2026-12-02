"""Reduce the completed, locally mirrored Standard sweep to one row per benchmark and policy."""
import csv
from collections import Counter
import hashlib
import json
from math import isclose
from pathlib import Path
import sys

w=Path(__file__).resolve().parent
args=sys.argv[1:]
if args:
    d=Path(args[0]).resolve()
else:
    job=json.loads((w/'dec01-item8-jobs.json').read_text())['standard']
    candidates=list((w/'dec01-item8-artifacts').glob(job+'-*/study/summary.json'))
    if len(candidates)!=1:raise SystemExit('Expected exactly one completed and mirrored allocation attempt')
    d=candidates[0].parent
out=Path(args[1]) if len(args)>1 else w/'dec01-item8-analysis'
out.mkdir(parents=True,exist_ok=True)
s=json.loads((d/'summary.json').read_text())
manifest=d.parent/'input.jsonl'
expected='e68e4977b32fbbe382eb0dca34c999e6138664a22a7f5b94fcb3b90b6d3b27ed'
assert s['gpu']['name']=='NVIDIA L40S' and s['manifest_sha256']==hashlib.sha256(manifest.read_bytes()).hexdigest()==expected
def rows(path):return [json.loads(l) for l in path.read_text().splitlines()]
ids=[r['prompt_id'] for r in rows(manifest)]
assert len(ids)==len(set(ids))==464 and Counter(r['dataset'] for r in rows(manifest))==s['counts']
allrows={n:rows(d/'timed'/n/'records.jsonl') for n in s['arms']}
assert len(allrows)==12
for n,rr in allrows.items():
 assert [r['prompt_id'] for r in rr]==ids and all(r['status']=='ok' and r['manifest_sha256']==expected and r['completion_tokens']==len(r['token_ids']) for r in rr)
result=[]
for fmt in ('int4','nvfp4','int8','fp8'):
 for delta in (0,1):
  name=f'{fmt}_d{delta}';a=s['arms'][name];rr=allrows[name];tr=rows(d/'traced'/name/'records.jsonl')
  assert [r['prompt_id'] for r in tr]==ids and [r['token_ids'] for r in rr]==[r['token_ids'] for r in tr] and a['replay']['exact_match']==464
  for ds in ['all','gsm8k','humaneval','mbpp','chat']:
   part=lambda r:[x for x in r if ds=='all' or x['dataset']==ds]
   alt=part(rr);met=a['metrics'][ds];pf=a['profile'][ds];n=len(alt)
   sec=sum(r['latency_s'] for r in alt);nt=sum(r['completion_tokens'] for r in alt)
   assert n==met['prompts'] and isclose(nt/sec,met['tok_per_s']) and isclose(pf['matches']/pf['proposed'],pf['bf16_argmax_agreement'])
   v=dict(job=s['gpu']['job'],gpu_uuid=s['gpu']['uuid'],format=fmt,delta=delta,buffer=48 if not delta else 64,dataset=ds,prompts=n,tokens=nt,seconds=sec,tokens_per_s=nt/sec,**pf)
   for label,base in [('stock','direct_stock_d0'),('matched',f'direct_d{delta}'),('bf16','bf16')]:
    c=a['comparisons'][base][ds]; refsec=sum(r['latency_s'] for r in part(allrows[base]))
    ratio=c['completion_time_speedup']
    assert c['pairs']==n and isclose(ratio['estimate'],refsec/sec)
    v['wall_vs_'+label]=ratio['estimate']
    v['wall_vs_'+label+'_lo'],v['wall_vs_'+label+'_hi']=ratio['paired_95pct']
    ratio=c['token_rate_speedup'];v['throughput_vs_'+label]=ratio['estimate']
    v['throughput_vs_'+label+'_lo'],v['throughput_vs_'+label+'_hi']=ratio['paired_95pct']
   result.append(v)
f=out/'table_middle_precision_standard.csv'
with f.open('w',newline='') as stream:
 wr=csv.DictWriter(stream,fieldnames=list(result[0]),lineterminator='\n');wr.writeheader();wr.writerows(result)
proof=dict(job=s['gpu']['job'],gpu=s['gpu'],aligned_ids=ids.__len__(),trace_matches=8*464,rows=len(result),manifest_sha256=expected,
           native_summary_sha256=hashlib.sha256((d/'summary.json').read_bytes()).hexdigest(),table_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
(out/'verification.json').write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps(proof))
