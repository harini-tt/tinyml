"""Check all actual pilot verification rounds against the original DLoop code.
Each round is conditioned on the same prefix as SGLang, not a previous HF decode.
"""
from pathlib import Path
from collections import Counter
import json
import torch
from transformers import AutoModelForCausalLM,DynamicCache
from experiments.acl2027.panels import read
from experiments.acl2027.preflight import MODEL,TARGET,sha
assert sha(Path("ref_model.py"))=='3aee9d5665a4dd696913852ce6e4349b20b540aba1c5f83ea4fab61cf67bfdd4'
from ref_model import DFlashDraftModel,extract_context_feature
@torch.inference_mode()
def check():
    root=Path('runs/dpilot17/dloop')
    prompts={r['prompt_id']:r['input_ids'] for r in read(Path('acl-inputs/standard.jsonl'))}
    data=read(root/'loop.jsonl')
    draft=DFlashDraftModel.from_pretrained('checkpoints/sglang/dloop',dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    target=AutoModelForCausalLM.from_pretrained(MODEL,revision=TARGET,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    records=[]
    for row in read(root/'records.jsonl'):
        prefix=prompts[row['prompt_id']]
        inp=torch.tensor([prefix+row['token_ids']],device='cuda')
        out=target(inp,output_hidden_states=True,use_cache=False,logits_to_keep=1)
        ctx=extract_context_feature(out.hidden_states,draft.target_layer_ids)
        pos=torch.arange(inp.shape[1]+256,device='cuda')[None]
        for tr in data:
            if tr['rid']!=row['rid']:continue
            start=tr['start']
            ids=torch.tensor(tr['ids'],device='cuda')
            assert ids[0]==inp[0,start]
            cache=DynamicCache()
            carry=[]
            ref_stages=0
            for j in range(17):
                L=15*j
                block=torch.full((1,16),151669,dtype=torch.long,device='cuda')
                block[0,0]=ids[0] if not j else top[0,-1]
                h=draft(target_hidden=ctx[:,:start] if not j else ctx[:,:0,:],
                    noise_embedding=target.model.embed_tokens(block),
                    position_ids=pos[:,:start+16] if not j else pos[:,start+1:start+L+16],
                    past_key_values=cache,use_cache=True,is_causal=False,
                    extra_kv_hidden=torch.cat(carry,dim=1)[:,:L-1] if j else None)[:,1:]
                cache.crop(start)
                carry.append(h)
                z=target.lm_head(h).float()
                best,top=z.log_softmax(-1).max(-1)
                score=float(best.sum())
                if j<tr['stages']:
                    match=int((top[0]==ids[L+1:L+16]).sum().item())
                    raw=tr['scores'][j]
                    records.append(dict(prompt=row['prompt_id'],stage=j,match=match,ref=score,worker=raw,
                                        open_match=(score>=-.5)==(raw>=-.5),start=start))
                ref_stages+=1
                if score<-.5:break
            last=records[-1]
            last.update(ref_stages=ref_stages,worker_stages=tr['stages'])
    decisions=[x for x in records if 'ref_stages' in x]
    assert len(decisions)==sum(r['checks'] for r in read(root/'records.jsonl'))
    stats=dict(gates=len(records),equal=sum(x['open_match'] for x in records),rounds=len(decisions),
         same_length=sum(x['ref_stages']==x['worker_stages'] for x in decisions),
         reference=Counter(x['ref_stages'] for x in decisions),worker=Counter(x['worker_stages'] for x in decisions),
         proposed=len(records)*15,matches=sum(x['match'] for x in records))
    Path('runs/reference-pilot-details.json').write_text(json.dumps(records))
    Path('runs/reference-pilot-summary.json').write_text(json.dumps(stats))
    print(stats)
check()
