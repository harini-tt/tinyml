"""Independently check the first three stages on fixed histories with the published model."""
import json,sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,DynamicCache
from .preflight import TARGET,MODEL,sha
from .panels import read

@torch.inference_mode()
def main():
    assert sha(Path("ref_model.py"))=='3aee9d5665a4dd696913852ce6e4349b20b540aba1c5f83ea4fab61cf67bfdd4'
    from ref_model import DFlashDraftModel,extract_context_feature
    root=Path('runs/dsmoke17/forced')
    prompts={r['prompt_id']:r['input_ids'] for r in read(Path('acl-inputs/smoke.jsonl'))}
    data=read(root/'loop.jsonl')
    draft=DFlashDraftModel.from_pretrained('checkpoints/sglang/dloop',dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    target=AutoModelForCausalLM.from_pretrained(MODEL,revision=TARGET,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    counts=[0,0,0]
    records=[]
    for row in read(root/'records.jsonl'):
        if row['n']<2:continue
        inp=torch.tensor([prompts[row['prompt_id']]],device='cuda')
        tr=next(t for t in data if t['rid']==row['rid'])
        out=target(inp,output_hidden_states=True,use_cache=False,logits_to_keep=1)
        ctx=extract_context_feature(out.hidden_states,draft.target_layer_ids)
        start=inp.shape[1]
        assert tr['start']==start
        pos=torch.arange(start+256,device='cuda')[None]
        ids=torch.tensor(tr['ids'],device='cuda')
        cache=DynamicCache()
        carry=[]
        for j in range(3):
            L=15*j
            block=torch.full((1,16),151669,dtype=torch.long,device='cuda')
            block[0,0]=ids[L]
            h=draft(target_hidden=ctx if not j else ctx[:,:0,:],
                noise_embedding=target.model.embed_tokens(block),
                position_ids=pos[:,:start+16] if not j else pos[:,start+1:start+L+16],
                past_key_values=cache,use_cache=True,is_causal=False,
                extra_kv_hidden=torch.cat(carry,dim=1)[:,:L-1] if j else None)[:,1:]
            cache.crop(start)
            carry.append(h)
            z=target.lm_head(h).float()
            best,top=z.log_softmax(-1).max(-1)
            match=int((top[0]==ids[L+1:L+16]).sum().item())
            counts[j]+=match
            records.append(dict(prompt=row['prompt_id'],stage=j,match=match,ref=float(best.sum()),worker=tr['scores'][j]))
    size=len(records)*5
    print('Matched tokens per stage',counts,'out of',size,flush=True)
    Path('runs/reference-details.json').write_text(json.dumps(records,indent=2))
    assert size>=120 and min(counts)/size>=.93
    Path('runs/reference-ok.json').write_text(json.dumps(dict(code=Path('build.sha256').read_text().strip(),counts=counts,size=size)))
if __name__=='__main__':main()
