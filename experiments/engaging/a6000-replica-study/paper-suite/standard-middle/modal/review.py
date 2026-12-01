
from pathlib import Path
import hashlib,json,math,os,sys
from collections import Counter
models=Path(sys.argv[1]);d=Path(sys.argv[2]);job=sys.argv[3];action=sys.argv[4]
receipt=d/'pilot-review.json'
if not receipt.is_file():raise SystemExit('Pilot has not completed')
q=json.loads(receipt.read_text())
assert q['gpu']['provider']=='modal' and q['gpu']['uuid']
if q['gpu']['name']!='NVIDIA L40S' or q['gpu']['job']!=job or len(set(q['smoke_arms']))!=12:raise ValueError('GPU or smoke coverage differs')
def load(f):
 return [json.loads(l) for l in f.read_text().splitlines()]
data=load(d.parent/'input.jsonl')
assert hashlib.sha256((d.parent/'input.jsonl').read_bytes()).hexdigest()=='e68e4977b32fbbe382eb0dca34c999e6138664a22a7f5b94fcb3b90b6d3b27ed'
ds=['gsm8k','humaneval','mbpp','chat']
expected=[next(r['prompt_id'] for r in data if r['dataset']==k) for k in ds]
assert q['prompt_ids']==expected
revision='b968826d9c46dd6066d109eabc6255188de91218'
assert (d.parent/'source-revision').read_text().strip()=='1980ac68f81aa1dfd4c6e16ea3f02e5b2fb9184e'
smoke_ids=[r['prompt_id'] for k,num in zip(ds,[2,2,1,1]) for r in [x for x in data if x['dataset']==k][:num]]
formats=('int4','int8','fp8','nvfp4')
expected_arms={'bf16','direct_stock_d0','direct_d0','direct_d1'}.union(
    {fmt+'_d'+str(delta) for fmt in formats for delta in (0,1)})
assert set(q['smoke_arms'])==expected_arms
assert set(q['pilot'])=={'bf16','direct_stock_d0','fp8_d0','int4_d1'}
assert set(q['divergence'])==set(q['pilot'])-{'bf16'}
def check_model(n,folder,smoke=False,traced=False):
 meta=json.loads((folder/'meta.json').read_text())
 argv=meta['argv']
 env=meta['env']
 def arg(k):return argv[argv.index(k)+1] if k in argv else None
 assert arg('--dtype')=='bfloat16' and arg('--kv-cache-dtype')=='bf16' and arg('--max-running-requests')=='1'
 assert (env.get('TINYML_HIER_TIMING')=='1')==traced
 if n=='bf16' or n.startswith('direct_'):
  assert arg('--model-path')=='Qwen/Qwen3-8B' and arg('--revision')==revision and arg('--quantization') is None
  if n=='bf16':
   assert arg('--speculative-algorithm') is None
  elif n=='direct_stock_d0':
   assert arg('--speculative-draft-model-path')=='z-lab/Qwen3-8B-DFlash-b16' and arg('--speculative-draft-model-revision')=='9b41424b7109f9c5413454f481b09a82b85333f4'
  else:
   assert arg('--speculative-draft-model-path').endswith('qwen3_8b-drafter-int8') and env['TINYML_HIER_DELTA']==n[-1] and env['TINYML_HIER_MODE']=='draft-w8'
 else:
  fmt,delta=n.split('_d')
  middle=arg('--model-path')
  if fmt=='nvfp4':assert middle.endswith('qwen3_8b-replica-nvfp4-a16-q276-lmhead-w8')
  else:assert Path(middle).resolve()==(models/fmt).resolve()
  assert arg('--quantization')=='compressed-tensors' and arg('--speculative-draft-model-path').endswith('qwen3_8b-drafter-int4')
  assert env['TINYML_HIER_MODE']=='hier' and env['TINYML_HIER_TARGET']=='Qwen/Qwen3-8B' and env['TINYML_HIER_TARGET_REVISION']==revision
  assert (env['TINYML_HIER_DELTA'],env['TINYML_HIER_BUFFER'])==(delta,{'0':'48','1':'64'}[delta])
  assert env['TINYML_HIER_SHARED_PREFILL']=='1' and env['TINYML_HIER_CHECK_PREFILL_KV']==str(int(smoke))
  assert (env.get('TINYML_HIER_RISK_CAP')=='0.5')==(delta=='0')
 if n!='bf16':assert arg('--speculative-algorithm')=='DFLASH' and arg('--speculative-num-draft-tokens')=='16'
for n in sorted(expected_arms):
 folder=d/'smoke'/n
 rows=load(folder/'records.jsonl')
 assert [r['prompt_id'] for r in rows]==smoke_ids
 for r,cap in zip(rows,[96,1,96,2,96,96]):
  assert 0<len(r['token_ids'])==r['completion_tokens']<=r['generation_budget']<=cap
  assert r['status']=='ok' and r['phase']=='smoke' and not r['backend']['synthetic'] and r['manifest_sha256']==q['manifest_sha256']
 check_model(n,folder,smoke=True,traced=n.split('_')[0] in formats)
print('Verified all 12 native smoke configurations and 72 short/EOS controls.')
for n,m in q['pilot'].items():
 check_model(n,d/'pilot'/'timed'/n)
 rows=load(d/'pilot'/'timed'/n/'records.jsonl')
 assert [r['prompt_id'] for r in rows]==expected and [r['dataset'] for r in rows]==ds
 assert all(r['status']=='ok' and r['phase']=='evaluation' and not r['backend']['synthetic'] for r in rows)
 assert not any('TINYML_HIER_TIMING' in r['backend']['configured_plugin'] for r in rows)
 if n in ('fp8_d0','int4_d1'):
  check_model(n,d/'pilot'/'traced'/n,traced=True)
  tr=load(d/'pilot'/'traced'/n/'records.jsonl')
  assert [(r['prompt_id'],r['token_ids']) for r in rows]==[(r['prompt_id'],r['token_ids']) for r in tr]
  assert m['replay']['exact_match']==len(expected)
  assert 0<m['profile']['all']['bf16_argmax_agreement']<=1 and m['profile']['all']['mean_round_ms']>0
 groups=json.loads((d/'pilot'/'timed'/n/'groups.json').read_text())
 assert [g['prompt_ids'] for g in groups]==[[i] for i in expected]
 rate=sum(r['completion_tokens'] for r in rows)/sum(g['elapsed_s'] for g in groups)
 assert math.isfinite(rate) and rate>0 and math.isclose(rate,m['metrics']['all']['tok_per_s'])
 meta=json.loads((d/'pilot'/'timed'/n/'meta.json').read_text());argv=meta['argv'];target=argv[argv.index('--model-path')+1];drafter=argv[argv.index('--speculative-draft-model-path')+1] if '--speculative-draft-model-path' in argv else None
 print(n,'rows',len(rows),'tokens',sum(r['completion_tokens'] for r in rows),'tok/s',round(m['metrics']['all']['tok_per_s'],2),'target',target,'drafter',drafter)
for n,t in q['divergence'].items():
 assert t['prompts']==4
 print(n,'independent BF16 first differences',{k:v for k,v in t.items() if k!='gaps'},'gaps',t['gaps'])
print('job,uuid',job,q['gpu']['uuid'],'sha256',hashlib.sha256(receipt.read_bytes()).hexdigest())
if action=='yes':
 for n in ('direct_stock_d0','fp8_d0'):
  t=q['divergence'][n]
  if t['length_only'] or any(g>.25+1e-4 for g in t['gaps']):raise SystemExit('Independent exact control needs further review')
 t=q['divergence']['int4_d1']
 if t['length_only'] or any(g>1.25+1e-4 for g in t['gaps']):raise SystemExit('Independent relaxed control needs further review')
 f=d/'pilot-reviewed.sha256'; h=hashlib.sha256(receipt.read_bytes()).hexdigest()+'\n'
 if f.exists():assert f.read_text()==h
 else:
  tmp=f.with_suffix('.pending')
  tmp.write_text(h)
  tmp.replace(f)
 print('Pilot released')
