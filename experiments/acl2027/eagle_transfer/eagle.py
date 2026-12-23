"""Single-GPU EAGLE-3 control for Qwen3-8B. Use the exact STEVE greedy timing loop."""
import hashlib,json,os,sys,time,subprocess,math
from pathlib import Path
from experiments.acl2027 import run_arm as runner
from experiments.acl2027.panels import read,digest
from experiments.acl2027.preflight import TARGET,MODEL
BASE=Path('runs/vfull17')
CAL=Path('eagle-calibration.jsonl')
DRAFT='checkpoints/sglang/eagle3'
WEIGHTS='c36487721eb0e5011a82212dae922d59db04ff0acd35564165d62fed97d06c45'
REV='c97616087f502097fbe7db7db5d3f3c854d350cd'
PANEL=Path('acl-inputs/standard.jsonl')
PILOT=Path('experiments/acl2027/compare_ids.json')
GRID=dict(chain3=(3,1,4),chain6=(6,1,7),tree16=(5,4,16),tree60=(8,10,60))
E=Path('runs/eagle')
def get(f):return json.loads(Path(f).read_text())
def check_weights():
    assert digest(CAL)=='98c4f628d204a06674a2df32af0fca0948f5887bc82f88b2025ed482bcd242b1'
    assert digest(PANEL)=='c6c453380356a2e3af56af6f93577f77fd4fd6110744dec106cc061d3a74404a'
    assert digest(Path(DRAFT)/'config.json')=='e6a06801be479a1db0d6627433a1d5a4efcb5e3d1392a74dbed068197348dfa5'
    with open(Path(DRAFT)/'model.safetensors','rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==WEIGHTS
    std=read(PANEL)
    assert len(std)==464 and len(read(CAL))==32
    assert not ({r['prompt_id'] for r in std}&{r['prompt_id'] for r in read(CAL)})
    assert not ({tuple(r['input_ids']) for r in std}&{tuple(r['input_ids']) for r in read(CAL)})
    assert get('runs/preflight.json')['code']==Path('build.sha256').read_text().strip()
    assert (BASE/'validated.json').is_file() and get(BASE/'validated.json')['complete']
    assert get(BASE/'validated.json')['gpu']==get('runs/preflight.json')['gpu']
def one(kind,setting,mode):
    replica=kind=='eagle4'
    assert kind in ('eagle','eagle4') and mode in ('pilot','full')
    dest=E/setting/kind/mode
    steps,k,n=GRID[setting]
    arm='replica_dflash' if replica else 'direct_d0'
    args=runner.arguments(['--out',str(dest),'--panel','standard','--arm',arm,'--temp','0','--seed','17'])
    old_configure=runner.configure
    def configure(a,check=True):
        argv,env,role,cfg=old_configure(a,check)
        argv[argv.index('--speculative-algorithm')+1]='EAGLE3'
        argv[argv.index('--speculative-draft-model-path')+1]=DRAFT
        argv[argv.index('--speculative-draft-model-quantization')+1]='unquant'
        argv[argv.index('--speculative-num-draft-tokens')+1]=str(n)
        argv+=['--speculative-num-steps',str(steps),'--speculative-eagle-topk',str(k)]
        env={k:v for k,v in env.items() if not k.startswith(('STEVE_','TINYML_'))}
        if setting=='tree60':argv[argv.index('--context-length')+1]='1280'
        env['TINYML_HIER_MODE']='off'
        env['SGLANG_ENABLE_OVERLAP_PLAN_STREAM']='0'
        if replica:env['STEVE_EAGLE_EMBED']='1'
        if not replica:assert MODEL in argv and TARGET in argv
        assert '--disable-radix-cache' in argv and '--disable-cuda-graph' not in argv
        assert '--disable-overlap-schedule' not in argv
        return argv,env,'eagle3_replica' if replica else 'eagle3_bf16',cfg
    runner.configure=configure
    old_select=runner.selection
    def selected(a):
        rows,eos,lock=old_select(a)
        if mode=='full':
            assert get(E/'selection.json')['winner']==setting
            assert validate(kind,setting,'pilot')['passed']
            return rows,eos,lock
        chosen=get(PILOT)
        pilot={r['prompt_id']:r for r in rows}
        rows=read('acl-inputs/smoke.jsonl')+[pilot[x] for x in chosen]+read(CAL)
        assert len(rows)==len({x['prompt_id'] for x in rows})==48
        for r in rows:
            r['rid']=hashlib.sha256((r['prompt_id']+'/17/'+arm).encode()).hexdigest()[:32]
        return rows,eos,lock
    runner.selection=selected
    args.eagle3=dict(kind=kind,mode=mode,setting=setting,params=[steps,k,n],revision=REV,weights=WEIGHTS,code=digest(__file__))
    runner.run(args)
    print('PANEL OK',validate(kind,setting,mode),flush=True)
def validate(kind,setting,mode):
    f=E/setting/kind/mode
    cfg=get(f/'configuration.json')
    done=get(f/'complete.json')
    resolved=get(f/'resolved.json')
    prev='fa127fdf292af9e61ae89456f56cdf3aa1eaf9ce00c118e7b30acb41c0ed4de0'
    original=(mode=='pilot' and kind=='eagle')
    assert cfg['args']['eagle3']['code'] in ([prev,'3984ac5db4a5383be07c4560b970c38e00a94558d2d60a6d569db93ac81ac2c3',digest(__file__)] if original else [digest(__file__)])
    assert cfg['gpu']==done['gpu']==get(BASE/'validated.json')['gpu']
    assert resolved['speculative_algorithm']=='EAGLE3' and resolved['disable_radix_cache']
    assert resolved['kv_cache_dtype']=='bf16' and resolved['speculative_draft_model_quantization'] is None
    assert cfg['args']['eagle3']['params']==list(GRID[setting])
    replica=kind=='eagle4'
    if replica:
        assert resolved['quantization']=='compressed-tensors' and 'replica-nvfp4-a16' in resolved['model_path']
    else:
        assert resolved['quantization'] is None and resolved['model_path']==MODEL
    rows=read(f/'records.jsonl')
    eos={151643,151645}
    assert done['records_sha256']==digest(f/'records.jsonl')
    inp=read(PANEL)
    if mode=='pilot':inp=read('acl-inputs/smoke.jsonl')+inp[:4]+read(CAL)
    assert len(rows)==done['n']==len(inp)
    for x,p in zip(rows,inp,strict=True):
        assert x['prompt_id']==p['prompt_id'] and x['n']==len(x['token_ids']) and x['cap']==p['cap']
        assert x['prompt_tokens']==len(p['input_ids']) and 0<x['n']<=p['cap']
        assert x['cached'] in (0,None) and math.isfinite(x['seconds']) and x['seconds']>0
        assert x['ended']==(x['token_ids'][-1] in eos) and not eos.intersection(x['token_ids'][:-1])
        assert x['ended'] or x['n']==x['cap']
        assert x['seed']==17 and x['temperature']==0
        assert x['n']==1 or x['checks']>0
    audit={}
    if mode=='pilot':
        ref='int4' if replica else 'direct'
        known=read('eagle-ref/dsmoke17/'+ref+'/records.jsonl')+read('eagle-ref/dpilot17/'+ref+'/records.jsonl')
        pairs=list(zip(rows[:16],known,strict=True))
        assert all(x['prompt_id']==p['prompt_id'] for x,p in pairs)
        assert all(x['token_ids'][0]==p['token_ids'][0] for x,p in pairs)
        same=sum(x['token_ids']==p['token_ids'] for x,p in pairs)
        common=0
        for x,p in pairs:
            for a,b in zip(x['token_ids'],p['token_ids']):
                if a!=b:break
                common+=1
        assert rows[4]['n']==2 and rows[4]['ended'] and rows[5]['n']==1 and rows[6]['n']==2
        assert rows[8]['token_ids']==rows[9]['token_ids']==rows[10]['token_ids']
        print('REFERENCE',same,common,flush=True)
        assert same>=10 and common>=240
        audit=dict(smoke_plus_pilot_matches=same,common_prefix_tokens=common)
        rows=rows[16:]
    seconds=sum(x['seconds'] for x in rows)
    tokens=sum(x['n'] for x in rows)
    checks=sum(x['checks'] for x in rows)
    tau=(tokens-len(rows))/checks
    assert 1.12<tau<=GRID[setting][2]+.01 and 6<tokens/seconds<1200
    return dict(name=kind,setting=setting,mode=mode,temperature=0,records=len(rows),tokens=tokens,tps=tokens/seconds,seconds=seconds,checks=checks,
                tau=tau,sha=done['records_sha256'],gpu=done['gpu'],passed=True,peak_mib=done['memory']['peak_mib']['decode'],**audit)
def execute(kind,setting,mode):
    path=E/setting/kind/mode
    path.parent.mkdir(parents=True,exist_ok=True)
    if not (path/'complete.json').exists():
        assert not path.exists()
        log=path.with_suffix('.log')
        print('START',kind,setting,mode,time.time(),flush=True)
        with log.open('w') as f:
            subprocess.run([sys.executable,'-u',__file__,'run',kind,setting,mode],stderr=subprocess.STDOUT,stdout=f,check=True)
    result=validate(kind,setting,mode)
    print('VALIDATED',result,flush=True)
    return result
def review():
    check_weights()
    trials=[execute('eagle',k,'pilot') for k in GRID]
    winner=min(trials,key=lambda x:x['seconds'])['setting']
    execute('eagle4',winner,'pilot')
    runner.dump(E/'selection.json',dict(winner=winner,trials=trials,code=digest(__file__)))
    print('PILOTS COMPLETE',winner,flush=True)
def full():
    check_weights()
    info=get(E/'selection.json')
    assert info['code']==digest(__file__) and info['winner']==min(info['trials'],key=lambda x:x['seconds'])['setting']
    winner=info['winner']
    assert all(validate('eagle',k,'pilot')['passed'] for k in GRID)
    assert validate('eagle4',winner,'pilot')['passed']
    outputs=[execute(k,winner,'full') for k in ('eagle','eagle4')]
    runner.dump(E/'validated.json',dict(complete=True,selection=info,results=outputs,code=digest(__file__)))
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='pilot':review()
    elif sys.argv[1]=='full':full()
    elif sys.argv[1]=='run':one(*sys.argv[2:])
    else:raise ValueError(sys.argv)
