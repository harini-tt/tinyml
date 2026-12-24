import asyncio,aiohttp,sys,json,hashlib,shutil
from pathlib import Path
name,urls=json.load(sys.stdin)
dest=Path(name)
m=json.loads(Path('scale-data/modal.json').read_text())[name]
d=dest.parent
d.mkdir(parents=True,exist_ok=True)
for f in (Path('scale-data')/d).glob('*.json'):shutil.copy(f,d/f.name)
lock=Path('runs')/(d.name+'-'+dest.name+'.sha256')
async def part(s,url):
 for i in range(6):
  try:
   async with s.get(url) as z:
    assert z.status in (200,206)
    body=await z.read()
    assert body
    return body
  except Exception as e:
   if i==5:raise ValueError(type(e).__name__) from None
   await asyncio.sleep(2**i)
async def main():
 if dest.exists():
  with dest.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==lock.read_text()
  return
 tmp=dest.with_suffix('.incomplete')
 h=hashlib.sha256()
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120),connector=aiohttp.TCPConnector(limit=16)) as s:
  with tmp.open('wb') as f:
   for i in range(0,len(urls),32):
    for data in await asyncio.gather(*(part(s,u) for u in urls[i:i+32])):
     f.write(data);h.update(data)
    if i%128==0:print(name,round(f.tell()/1e9,2),flush=True)
 assert tmp.stat().st_size==m['size']
 with tmp.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h.hexdigest()
 if m['b']==8:
  from experiments.acl2027.preflight import CHIPS
  assert h.hexdigest()==CHIPS[d.name]
 print('verified transfer',name,m['size'],h.hexdigest(),flush=True)
 lock.write_text(h.hexdigest())
 tmp.replace(dest)
asyncio.run(main())
