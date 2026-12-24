"""Single-card Qwen3 scale study. Reruns require the same locked inputs and code."""
from pathlib import Path
from types import SimpleNamespace
import json,sys,math
from experiments.acl2027 import suite
from experiments.acl2027.run_arm import dump,gpu_info
from experiments.acl2027.panels import read,digest
from experiments.acl2027.preflight import verify_package
from experiments.acl2027.loop_sweep import STD_SHA
stage,b=sys.argv[1:3]
b=int(b)
assert b in (4,8,14,32)
key=f'qwen3_{b}b'
arms=['hier_d1','direct_d1','direct_d0','hier_d0']
if b in (8,14):arms=arms[::-1]
R=Path('runs')
std=read('acl-inputs/standard.jsonl')
sm=read('acl-inputs/smoke.jsonl')
get=lambda p:json.loads(Path(p).read_text())
assert __debug__ and digest('acl-inputs/standard.jsonl')==STD_SHA and len(std)==464
assert len(sm)==12 and len({i['dataset'] for i in std[:4]})==4
assert [r['prompt_id'] for r in std[:4]]==get('experiments/acl2027/compare_ids.json')
def plan(a):
 pairs=[]
 for arm in arms:
  cmd=['--model',key,'--arm',arm,'--temp','0','--seed','17','--panel','smoke' if a.stage=='smk' else 'standard','--out',str(a.root/arm)]
  if a.stage=='pilot':cmd+=['--limit','12']
  pairs.append((arm,cmd))
 return pairs
def path(s,n):return R/f'{s}{n}'
def validate(s,n):
 base=path(s,n)
 valid=get(base/'validated.json')
 assert valid['complete'] and valid['gpu']==gpu and valid['code']==code
 pre=get(R/f'prepared{n}.json')
 assert pre['gpu']==gpu and pre['size']==n and pre['code']==code
 src=sm if s=='smk' else std[:12] if s=='pilot' else std
 metrics={}
 for name in arms:
  arm=base/name
  cfg=get(arm/'configuration.json')
  info=get(arm/'resolved.json')
  done=get(arm/'complete.json')
  file=arm/'records.jsonl'
  assert done['gpu']==gpu==cfg['gpu'] and done['records_sha256']==digest(file)
  assert cfg['git']==code and cfg['args']['model']==f'qwen3_{n}b' and cfg['args']['arm']==name
  assert cfg['args']['temp']==0 and cfg['eos']==[151643,151645]
  env=cfg['env']
  hier=name.startswith('hier')
  assert env['TINYML_HIER_DELTA']==name[-1]
  assert info['speculative_algorithm'].upper()=='DFLASH'
  assert cfg['argv'][cfg['argv'].index('--speculative-num-draft-tokens')+1]==('7' if n==14 else '16')
  drafter=cfg['argv'][cfg['argv'].index('--speculative-draft-model-path')+1]
  assert drafter.endswith(f'qwen3_{n}b-drafter-int'+('4' if hier else '8'))
  if hier:
   assert env['TINYML_HIER_TARGET']==f'Qwen/Qwen3-{n}B' and env['TINYML_HIER_SHARED_PREFILL']=='1'
   assert env['TINYML_HIER_BUFFER']==('48' if name.endswith('0') else '64')
   assert f'qwen3_{n}b-replica' in info['model_path'] and info['quantization']=='compressed-tensors'
  else:assert info['model_path']==f'Qwen/Qwen3-{n}B' and info['quantization'] is None
  logs=(base/'logs'/f'{name}.txt').read_text(errors='replace')
  assert ('DeepSpec Qwen3-14B block7 alignment active' in logs)==(n==14)
  rows=read(file)
  assert len(rows)==len(src)
  for item,r in zip(src,rows,strict=True):
   assert item['prompt_id']==r['prompt_id'] and item['cap']==r['cap']
   assert r['seconds']>0 and r['n']==len(r['token_ids']) and all(0<=t<151936 for t in r['token_ids'])
  seconds=sum(r['seconds'] for r in rows)
  checks=sum(r['checks'] for r in rows)
  assert checks>0
  if s=='full':
   pilot=read(path('pilot',n)/name/'records.jsonl')
   assert [(r['token_ids'],r['checks']) for r in pilot]==[(r['token_ids'],r['checks']) for r in rows[:len(pilot)]]
  metrics[name]=dict(n=len(rows),checks=checks,seconds=seconds,tokens=sum(r['n'] for r in rows),peak=max(done['memory']['peak_mib'].values()),sha=done['records_sha256'])
 print('STAGE',s,n,metrics,flush=True)
 return metrics
root=path(stage,b)
assert stage in ('dry','smk','pilot','full')
if stage!='dry':
 code=verify_package()
 gpu=gpu_info()
 assert get(R/f'prepared{b}.json')['code']==code
 if stage in ('pilot','full'):validate('smk',b)
 if stage=='full':
  for n in set([32,8,b]):validate('pilot',n)
a=SimpleNamespace(stage=stage,root=root,only=None,dry=stage=='dry')
suite.main(a,planner=plan)
if stage!='dry':
 metrics=validate(stage,b)
 dump(root/'audited.json',dict(metrics=metrics,code=code,gpu=gpu))
