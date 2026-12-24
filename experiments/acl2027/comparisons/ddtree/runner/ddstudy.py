"""One matched comparison, published DLoop settings. Run with assertions enabled."""
from pathlib import Path
from types import SimpleNamespace as NS
import os, json, math, time, sys, subprocess
from experiments.acl2027.panels import read,digest
from experiments.acl2027.run_arm import dump,gpu_info
from experiments.acl2027 import suite
from experiments.acl2027.preflight import TARGET,MODEL,verify_package
from experiments.acl2027.loop_sweep import STD_SHA
R=Path('runs')
STD=Path('acl-inputs/standard.jsonl')
SMK=Path('acl-inputs/smoke.jsonl')
EOS=[151643,151645]
SEED=17
def load(p):return json.loads(Path(p).read_text())
def plan(a):
    names=['exact','linear'] if a.stage=='ddfull' else ['linear','exact']
    pairs=[]
    for name in names:
        args=['--out',str(a.root/name),'--panel','smoke' if a.stage=='ddsmoke' else 'standard',
              '--arm','hier_d0' if name=='exact' else 'direct_d0','--temp','0','--seed','17']
        if name=='linear':args+=['--loop-gate','-0.5','--no-loop-log']
        if a.stage=='ddpilot':args+=['--ids','experiments/acl2027/compare_ids.json']
        pairs.append((name,args))
    return pairs
def runstage(stage,dry=False):
    a=NS(stage=stage,root=R/stage,only=None,dry=dry)
    suite.main(a,planner=plan)
    if not dry:assert load(a.root/'validated.json')['complete']
def verify():
    gpu=gpu_info()
    flight=load(R/'preflight.json')
    assert gpu==flight['gpu'] and gpu.startswith('NVIDIA L40S,')
    assert flight['code']==load(R/'loop.json')['code']==verify_package()
    assert load(R/'loop.json')['sha256']=='11f7656566c6d8c98df759aeb3aef0376c9371facb9f1c05871e880d0443095f'
    return gpu,flight['code']
def load_models():
    import torch
    from transformers import AutoModelForCausalLM
    from ref_model import DFlashDraftModel
    torch.manual_seed(SEED)
    cfg=dict(dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True)
    target=AutoModelForCausalLM.from_pretrained(MODEL,revision=TARGET,**cfg).to('cuda').eval()
    draft=DFlashDraftModel.from_pretrained('checkpoints/sglang/dloop',**cfg).to('cuda').eval()
    assert (draft.block_size,draft.mask_token_id,list(draft.target_layer_ids))==(16,151669,[1,9,17,25,33])
    assert target.dtype==draft.dtype==torch.bfloat16
    assert target.config._attn_implementation=='sdpa' and target.config.num_hidden_layers==36
    return draft,target
def run_ref(stage):
    import torch
    import ddcheck
    from ref_linear import dflash_generate
    from ref_tree import dflash_tree_generate
    gpu,code=verify()
    draft,target=load_models()
    smk,std=read(SMK),read(STD)
    if stage=='refcheck':
        ddcheck.masks()
        for x in smk:
            tokens,steps=ddcheck.replay(draft,target,x,256,-.5,16,EOS)
            print('replayed',x['prompt_id'],len(tokens),len(steps),flush=True)
        # Force additional stages even on non-confident prompts.
        forced=dict(smk[3],cap=48)
        tokens,steps=ddcheck.replay(draft,target,forced,256,-1000.,2,EOS)
        assert max(w for w,j in steps)>257 and len(steps)>=2
        print('forced extensions passed',len(steps),flush=True)
    @torch.inference_mode()
    def timed(item,tree):
        fn=dflash_tree_generate if tree else dflash_generate
        opts=dict(tree_budget=256,stage_tree_budget=64) if tree else {}
        torch.cuda.synchronize()
        start=time.perf_counter()
        prompt=torch.tensor([item['input_ids']],device='cuda')
        reply=fn(draft,target,prompt,item['cap'],EOS,loop_gate=-.5,stage_cap=16,return_stats=True,**opts)
        ids=reply.output_ids[0,prompt.shape[1]:].tolist()
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        assert math.isfinite(elapsed) and elapsed>0 and 0<len(ids)<=item['cap']
        assert not set(ids[:-1]).intersection(EOS) and (len(ids)==item['cap'] or ids[-1] in EOS)
        assert all(0<=v<151936 for v in ids) and len(ids)==reply.num_output_tokens
        checks=len(reply.acceptance_lengths)
        assert checks>0 and sum(reply.acceptance_lengths)+1>=len(ids)
        return dict(prompt_id=item['prompt_id'],dataset=item['dataset'],arm='tree' if tree else 'hflinear',
               prompt_tokens=len(item['input_ids']),n=len(ids),cap=item['cap'],token_ids=ids,temperature=0,
               ended=ids[-1] in EOS,cap_hit=ids[-1] not in EOS,checks=checks,seconds=elapsed,
               stages_fired=reply.stages_fired,seed=SEED)
    if stage=='refcheck':
        for x in [smk[0],smk[3]]:
            out=timed(x,True)
            repeated,steps=ddcheck.replay(draft,target,x,256,-.5,16,EOS)
            assert out['token_ids']==repeated and out['checks']==len(steps)
    chosen=std[:4] if stage=='refcheck' else std
    root=R/stage
    root.mkdir(exist_ok=True)
    for name in ('tree','hflinear'):
        tree=name=='tree'
        dst=root/name
        dst.mkdir()
        dump(dst/'configuration.json',dict(arm=name,gpu=gpu,code=code,target=TARGET,draft=load(R/'loop.json'),
             gate=-.5,stage_cap=16,budget=256 if tree else None,stage_budget=64 if tree else None,
             engine='Transformers SDPA',panel=digest(STD),eos=EOS))
        for x in [smk[0],smk[3]]:timed(x,tree)
        path=dst/'records.jsonl'
        with path.open('x',buffering=1) as f:
            for i,x in enumerate(chosen,1):
                record=timed(x,tree)
                f.write(json.dumps(record,allow_nan=False)+'\n')
                if i<=5 or i%10==0 or i==len(chosen):print('DDRESULT',name,i,x['dataset'],record['n'],round(record['seconds'],4),flush=True)
                if stage=='reffull' and i<=4:
                    pilot=read(R/'refcheck'/name/'records.jsonl')[i-1]
                    assert pilot['prompt_id']==record['prompt_id'] and pilot['token_ids']==record['token_ids'] and pilot['checks']==record['checks']
        rows=read(path)
        assert [y['prompt_id'] for y in rows]==[x['prompt_id'] for x in chosen]
        dump(dst/'complete.json',dict(gpu=gpu,n=len(rows),records_sha256=digest(path),seconds=sum(y['seconds'] for y in rows)))
    print('REFERENCE COMPLETE',stage,flush=True)
def validate_both(pilot):
    gpu,code=verify()
    n=4 if pilot else 464
    stage='ddpilot' if pilot else 'ddfull'
    state=load(R/stage/'validated.json')
    assert state['gpu']==gpu and state['code']==code and state['complete']
    out={}
    for name in ['tree','hflinear','linear','exact']:
        base=R/(('refcheck' if pilot else 'reffull') if name in ('tree','hflinear') else stage)/name
        done=load(base/'complete.json')
        assert done['gpu']==gpu and done['n']==n and done['records_sha256']==digest(base/'records.jsonl')
        rows=read(base/'records.jsonl')
        assert len(rows)==n
        for x,r in zip(read(STD)[:n],rows,strict=True):
            assert (x['prompt_id'],len(x['input_ids']),x['cap'])==(r['prompt_id'],r['prompt_tokens'],r['cap'])
            assert r['n']==len(r['token_ids']) and r['seconds']>0 and r['checks']>=0
        out[name]=dict(n=n,seconds=sum(r['seconds'] for r in rows),tokens=sum(r['n'] for r in rows),
                      checks=sum(r['checks'] for r in rows),sha=done['records_sha256'])
    dump(R/('pilot_verified.json' if pilot else 'final_verified.json'),dict(gpu=gpu,code=code,arms=out))
    print('VALIDATED',out,flush=True)
if __name__=='__main__':
    a=sys.argv[1]
    assert __debug__ and digest(STD)==STD_SHA and len(read(STD))==464
    assert [r['prompt_id'] for r in read(STD)[:4]]==load('experiments/acl2027/compare_ids.json')
    assert len({r['dataset'] for r in read(STD)[:4]})==4
    if a=='dry':
        for phase in ('ddsmoke','ddpilot','ddfull'):runstage(phase,True)
    elif a=='refcheck':run_ref(a)
    elif a=='smoke':
        verify()
        subprocess.run([sys.executable,'-u',__file__,'refcheck'],check=True)
        runstage('ddsmoke')
        runstage('ddpilot')
        validate_both(True)
    elif a in ('full','reffull'):
        validate_both(True)
        if a=='reffull':run_ref(a)
        else:
            runstage('ddfull')
            subprocess.run([sys.executable,'-u',__file__,'reffull'],check=True)
            validate_both(False)
    else:raise ValueError(a)
