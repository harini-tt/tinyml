import os,sys,hashlib,json,time
from pathlib import Path
from huggingface_hub import snapshot_download
S=json.loads(Path('scale-data/sources.json').read_text())
def fetch(name):
 spec=S[name]
 for trial in range(6):
  try:
   p=Path(snapshot_download(repo_id=name,revision=spec['rev'],allow_patterns=list(spec['files']),max_workers=4))
   break
  except Exception as e:
   print('retry',name,type(e).__name__,flush=True)
   if trial==5:raise
   time.sleep(6)
 assert p.name==spec['rev']
 for f,(n,h) in spec['files'].items():
  path=p/f
  assert path.stat().st_size==n
  with path.open('rb') as r:
   if len(h)==64:assert hashlib.file_digest(r,'sha256').hexdigest()==h,f
   else:assert hashlib.sha1(('blob %d\0'%n).encode()+r.read()).hexdigest()==h,f
 print('verified',name,spec['rev'],flush=True)
 Path('runs/'+name.replace('/','_')+'.ready').write_text(str(p))
if __name__=='__main__':
 for s in sys.argv[1:]:
  fetch(f'Qwen/Qwen3-{s}B')
  if s=='32':fetch('AICP-Labs/qwen3-32b-dflash-en-zh')
  if s=='14':
   fetch('deepseek-ai/dflash_qwen3_14b_block7')
   fetch('BCCard/Qwen3-14B-NVFP4A16')
