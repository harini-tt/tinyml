"""Isolated checks of the official DDTree decoder before any evaluation."""
import torch
import ref_tree as tree
from types import SimpleNamespace as NS
from unittest.mock import patch
from transformers import Qwen3Config, Qwen3ForCausalLM
from ref_model import DFlashDraftModel

def masks():
    p=[-1,0,0,2,1,3]
    pos=tree.build_tree_attention(p,3,torch.float32,"cpu")[0,0]
    for i in range(len(p)):
        allowed=set(range(3))
        j=i
        while j>=0:
            allowed.add(j+3)
            j=p[j]
        assert set((pos[i]==0).nonzero().flatten().tolist())==allowed
        assert (pos[i,pos[i]!=0]==torch.finfo(torch.float32).min).all()
    assert tree._top1_leaf([None,1,2,7,9,6],p,[2,7,6])==5
    assert tree._top1_leaf([None,1,2,7,9,6],p,[1,7]) is None
    x=torch.arange(18).reshape(1,1,9,2)
    layer=NS(keys=x,values=x+30)
    tree._compact_cache(NS(layers=[layer]),3,torch.tensor([0,2,3,5]))
    assert torch.equal(layer.keys,x[:,:,[0,1,2,3,5,6,8]]) and torch.equal(layer.values,layer.keys+30)
    score=torch.tensor([[-.02,-4],[-.03,-3],[-.01,-5]])
    toks,parents,depths=tree.build_bestfirst(score,torch.arange(6).reshape(3,2),7)
    assert toks[:4]==[None,0,2,4] and depths[:4]==[0,1,2,3]
    assert all(0<=parents[j]<j and depths[j]==depths[parents[j]]+1 for j in range(1,len(parents)))

@torch.inference_mode()
def replay(draft,target,item,budget,gate,stages,stops):
    """Verify every returned token against the BF16 decision on its actual tree branch."""
    ids=torch.tensor([item['input_ids']],device=target.device)
    outids=[]
    steps=[]
    def hook(mod,args,kw,out):
        x=args[0][0]
        post=out.logits[0].argmax(-1).tolist()
        if 'attention_mask' not in kw:
            assert not outids and torch.equal(x,ids[0])
            outids.append(post[-1])
            return
        prefix=len(item['input_ids'])+len(outids)-1
        assert kw['past_key_values'].get_seq_length()==prefix+len(x)
        mask=kw['attention_mask'][0,0]
        assert mask.shape==(len(x),prefix+len(x)) and (mask[:,:prefix]==0).all()
        visible=mask[:,prefix:]==0
        assert visible.diagonal().all() and not visible.triu(1).any()
        depth=kw['position_ids'][0]-prefix
        assert torch.equal(visible.long().sum(1)-1,depth)
        assert x[0].item()==outids[-1]
        j=0
        while True:
            token=post[j]
            outids.append(token)
            children=(visible[:,j] & (depth==depth[j]+1) & (x==token)).nonzero().flatten()
            if len(children)==0:break
            assert len(children)==1
            j=children.item()
        steps.append((len(x),j))
    handle=target.register_forward_hook(hook,with_kwargs=True)
    try:
        result=tree.dflash_tree_generate(draft,target,ids,item['cap'],stops,tree_budget=budget,
                   stage_tree_budget=64,loop_gate=gate,stage_cap=stages,return_stats=False)
    finally:
        handle.remove()
    actual=result[0,len(item['input_ids']):].tolist()
    expected=outids[:item['cap']]
    for i,t in enumerate(expected):
        if t in stops:expected=expected[:i+1];break
    assert actual==expected and steps
    return actual,steps

def local():
    torch.set_num_threads(1)
    torch.manual_seed(19)
    masks()
    cfg=dict(vocab_size=96,hidden_size=32,intermediate_size=64,num_attention_heads=4,
             num_key_value_heads=2,head_dim=8,max_position_embeddings=1024,attn_implementation='sdpa')
    target=Qwen3ForCausalLM(Qwen3Config(num_hidden_layers=3,**cfg)).eval()
    dc=Qwen3Config(num_hidden_layers=1,num_target_layers=3,block_size=4,
                   dflash_config={'target_layer_ids':[1],'mask_token_id':95},**cfg)
    draft=DFlashDraftModel(dc).eval()
    ids=[1,2,3,7]
    with torch.inference_mode():
        truth=[]
        for i in range(18):
            truth.append(target(torch.tensor([ids+truth])).logits[0,-1].argmax().item())
        for k in (1,2,18):
            item=dict(input_ids=ids,cap=k)
            tokens,steps=replay(draft,target,item,12,0.,2,[])
            assert tokens==truth[:k]
        tokens,steps=replay(draft,target,item,12,0.,2,[truth[3]])
        assert tokens==truth[:truth.index(truth[3])+1]
        # Deliberately concentrated draft ensures two additional stages are reached.
        old=tree.torch.log_softmax
        def confident(z,dim):
            zz=torch.zeros_like(z)
            zz[:,5]=20
            return old(zz,dim=dim)
        with patch.object(tree.torch,'log_softmax',confident):
            tokens,steps=replay(draft,target,item,32,-1000.,2,[])
            assert tokens==truth and max(w for w,_ in steps)==161
    print('CPU PASS: tree construction, ancestry, KV compaction, forced extensions, greedy replay, EOS and caps')
if __name__=='__main__':local()
