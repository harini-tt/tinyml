"""Repack only the drafter and replica vocabulary. Never alter the BF16 target."""
import json,sys,hashlib,os,shutil,torch,gc,time
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
from experiments.acl2027.preflight import sha,verify_package,SGLANG,PIN
from experiments.acl2027.run_arm import dump,gpu_info
from tools.engaging.head_kernel import pack_rows
from importlib import metadata
S=Path('scale-data')
C=Path('checkpoints/sglang')
def read(p):return json.loads(Path(p).read_text())
def root(repo):
 d=Path(Path('runs/'+repo.replace('/','_')+'.ready').read_text())
 assert d.name==read(S/'sources.json')[repo]['rev']
 return d
def idx(p):
 if (p/'model.safetensors.index.json').exists():return read(p/'model.safetensors.index.json')['weight_map']
 with safe_open(p/'model.safetensors',framework='pt') as f:return {k:'model.safetensors' for k in f.keys()}
def tensor(p,key):
 with safe_open(p/idx(p)[key],framework='pt') as f:return f.get_tensor(key)
def checkcodes(original,raw,scale,bits,group):
 rows,columns=original.shape
 assert raw.dtype==torch.int32 and raw.shape==(rows,columns*bits//32)
 assert torch.isfinite(scale).all() and (scale>=0).all()
 sel=torch.linspace(0,rows-1,41).round().long()
 n=32//bits
 recovered=((raw[sel].long()[:,:,None]>>(torch.arange(n)*bits))&((1<<bits)-1)).reshape(len(sel),-1).float()-2**(bits-1)
 decoded=recovered*scale[sel].float().reshape(len(sel),-1).repeat_interleave(group,-1)
 orig=original[sel].float()
 err=(decoded-orig).norm()/orig.norm()
 assert err<(.025 if bits==8 else .19),float(err)
 return round(float(err),6)
def pack(w,bits):
 assert w.ndim==2 and w.dtype==torch.bfloat16
 m,k=w.shape
 assert k%128==0
 n=32//bits
 bias=2**(bits-1)
 raw=torch.empty(m,k//n,dtype=torch.int32)
 scale=torch.empty(m,k//128,dtype=w.dtype)
 for i in range(0,m,2048):
  x=w[i:i+2048].cuda().float().reshape(-1,128)
  s=(x.abs().amax(1)/(bias-.5)).to(w.dtype)
  q=(x/s.float()[:,None].clamp_min(1.e-30)).round().clamp(-bias,bias-1).int()+bias
  y=(q.reshape(-1,n)<<(torch.arange(n,device=x.device,dtype=torch.int32)*bits)).sum(1,dtype=torch.int32)
  raw[i:i+2048]=y.reshape(-1,k//n).cpu()
  scale[i:i+2048]=s.reshape(-1,k//128).cpu()
 return raw,scale
def prepare_draft(b,src,target):
 cfg=read(src/'config.json')
 assert cfg['num_hidden_layers']==5 and cfg['hidden_size']==5120
 if b==14:
  assert cfg['markov_rank']==0 and cfg['block_size']==7 and not cfg['enable_confidence_head']
  cfg['dflash_config']={k:cfg.pop(k) for k in ('target_layer_ids','mask_token_id')}
  cfg['architectures']=['DFlashDraftModel']
  cfg['rope_theta']=cfg.pop('rope_parameters')['rope_theta']
  for x in ('markov_rank','enable_confidence_head','num_anchors'):cfg.pop(x)
  for k in ('embed_tokens.weight','lm_head.weight'):
   u=tensor(src,k);v=tensor(target,('model.' if 'embed' in k else '')+k)
   assert torch.equal(u,v),(k,'draft differs from shared BF16 weights')
   del u,v
 for bits in (4,8):
  out=C/f'qwen3_{b}b-drafter-int{bits}'
  out.mkdir(parents=True,exist_ok=True)
  cfg['quantization_config']=read(S/'checkpoints/sglang'/f'qwen3_8b-drafter-int{bits}/config.json')['quantization_config']
  tensors={};errors={}
  for name in idx(src):
   if name in ('embed_tokens.weight','lm_head.weight'):continue
   w=tensor(src,name)
   if name.endswith(('o_proj.weight','gate_proj.weight','up_proj.weight','down_proj.weight')):
    raw,scale=pack(w,bits)
    errors[name]=checkcodes(w,raw,scale,bits,128)
    tensors[name+'_packed']=raw
    tensors[name+'_scale']=scale
    tensors[name+'_shape']=torch.tensor(w.shape,dtype=torch.int64)
   else:tensors[name]=w
  assert len(errors)==20 and len(tensors)==98 and 'fc.weight' in tensors and 'hidden_norm.weight' in tensors,(len(errors),len(tensors))
  save_file(tensors,out/'model.safetensors',metadata={'format':'pt'})
  dump(out/'config.json',cfg)
  dump(Path('runs')/f'pack{b}-{bits}.json',errors)
  print('packed drafter',b,bits,max(errors.values()),flush=True)
  del tensors
  gc.collect()
def prepare_rep(b,rep,target):
 out=C/f'qwen3_{b}b-replica-scale-w8'
 out.mkdir(parents=True,exist_ok=True)
 cfg=read(rep/'config.json')
 q=cfg['quantization_config']
 assert q['format']=='nvfp4-pack-quantized' and q['ignore']==['lm_head']
 q['ignore']=[]
 q['config_groups']['output_head_int8']=read(S/'checkpoints/sglang/qwen3_8b-replica-nvfp4-a16-q276-lmhead-w8/config.json')['quantization_config']['config_groups']['output_head_int8']
 assert q['config_groups']['group_0']['input_activations'] is None
 q['config_groups']['group_0']['format']=q['format']
 dump(out/'config.json',cfg)
 shutil.copy(target/'generation_config.json',out)
 mapping=idx(rep)
 assert torch.equal(tensor(rep,'model.embed_tokens.weight'),tensor(target,'model.embed_tokens.weight'))
 new={}
 for shard in sorted(set(mapping.values())):
  if mapping['lm_head.weight']!=shard:
   if not (out/shard).exists():os.link((rep/shard).resolve(),out/shard)
   assert os.path.samefile(rep/shard,out/shard)
   new.update({k:shard for k,v in mapping.items() if v==shard})
   continue
  with safe_open(rep/shard,framework='pt') as f:
   ts={k:f.get_tensor(k) for k in f.keys()}
   w=ts.pop('lm_head.weight')
   assert torch.equal(w,tensor(target,'lm_head.weight'))
   raw,scale=pack_rows(w.cuda())
   raw,scale=raw.cpu(),scale.cpu()[:,None].contiguous()
   print('W8 head RMS',checkcodes(w,raw,scale,8,w.shape[1]),flush=True)
   ts.update({'lm_head.weight_packed':raw,'lm_head.weight_scale':scale,'lm_head.weight_shape':torch.tensor(w.shape,dtype=torch.long)})
   save_file(ts,out/shard,metadata={'format':'pt'})
   new.update({k:shard for k in ts})
 dump(out/'model.safetensors.index.json',dict(weight_map=new,metadata={'total_size':sum((out/p).stat().st_size for p in set(new.values()))}))
def validate(b):
 target=root(f'Qwen/Qwen3-{b}B')
 cfg=read(target/'config.json')
 paths={}
 for role in ['drafter-int4','drafter-int8','replica-'+{4:'tuned-transfer-w8',8:'nvfp4-a16-q276-lmhead-w8'}.get(b,'scale-w8')]:
  d=C/f'qwen3_{b}b-{role}'
  a=read(d/'config.json')
  assert all(a[k]==cfg[k] for k in ('hidden_size','num_key_value_heads','num_attention_heads','vocab_size','head_dim'))
  q=a['quantization_config']['config_groups']
  m=idx(d)
  if 'replica' in role:
   assert a['num_hidden_layers']==cfg['num_hidden_layers']
   assert q['group_0']['weights']['num_bits']==4 and q['group_0']['input_activations'] is None
   assert q['output_head_int8']['weights']['num_bits']==8
   assert 'lm_head.weight_packed' in m and 'lm_head.weight' not in m
   assert sum(k.endswith('weight_packed') for k in m)==7*cfg['num_hidden_layers']+1
  else:
   assert a['num_hidden_layers']==5 and a['block_size']==(7 if b==14 else 16)
   assert a['dflash_config']['mask_token_id']==151669 and len(a['dflash_config']['target_layer_ids'])==5
   assert q[f'W{role[-1]}A16']['weights']['num_bits']==int(role[-1])
   assert sum(k.endswith('weight_packed') for k in m)==20
  for p in sorted(set(m.values())):
   f=d/p
   with safe_open(f,framework='pt') as t:assert set(t.keys())=={k for k,v in m.items() if v==p}
   paths[str(f)]=[f.stat().st_size,sha(f)]
 return paths
def env():
 assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(12,0)
 gpu=gpu_info()
 assert int(gpu.split(',')[2])>=93000
 versions={k:metadata.version(k).split('+')[0] for k in PIN}
 assert versions==PIN,versions
 origin=json.loads(metadata.distribution('sglang').read_text('direct_url.json'))
 if "vcs_info" in origin:
  assert origin["vcs_info"]["commit_id"]==SGLANG
 else:
  from urllib.parse import urlsplit,unquote
  uri=Path(unquote(urlsplit(origin["url"]).path))
  assert SGLANG[:16] in uri.parts and sha(uri)=="dda46753cd42874a5fa42436efa8d04023f6b5e306f8bff35ec28ca81b5e58c9"
  assert "ga3f0bff5b" in metadata.version('sglang')
 assert len(metadata.entry_points(group='sglang.srt.plugins',name='tinyml_hier'))==1
 return gpu
if __name__=='__main__':
 torch.set_num_threads(6)
 gpu=env();code=verify_package()
 cfg=Path('runs/preflight.json')
 if cfg.exists(): assert read(cfg)['gpu']==gpu
 dump(cfg,dict(gpu=gpu,code=code,pin=PIN))
 for arg in sys.argv[1:]:
  b=int(arg)
  target=root(f'Qwen/Qwen3-{b}B')
  if b in (32,14) and not Path(f'runs/prepared{b}.json').exists():
   draft=root('AICP-Labs/qwen3-32b-dflash-en-zh' if b==32 else 'deepseek-ai/dflash_qwen3_14b_block7')
   rep=Path('raw32') if b==32 else root('BCCard/Qwen3-14B-NVFP4A16')
   prepare_draft(b,draft,target)
   prepare_rep(b,rep,target)
  paths=validate(b)
  dump(Path(f'runs/prepared{b}.json'),dict(gpu=gpu,code=code,paths=paths,size=b,target=str(target)))
  print('MODEL READY',b,flush=True)
