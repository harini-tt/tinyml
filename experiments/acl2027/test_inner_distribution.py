"""Nested maximal coupling. Check the inner law, rollbacks and the actual outer law."""
from types import SimpleNamespace

import pytest
import torch

from tinyml_sglang.acl_diagnostics import Extension
from tinyml_sglang.distribution_draft import DraftRows, sampled_block
from tinyml_sglang.sampling import outer_check, relaxed_law


@pytest.mark.parametrize("delta", [0.,1.])
def test_nested_laws(delta):
    # Deliberately distinct q, r and p with a protected stop at index three.
    g=torch.Generator().manual_seed(876)
    q=torch.tensor([[.56,.15,.2,.09]])
    r=torch.tensor([[.20,.20,.30,.30]])
    p=torch.tensor([[.40,.20,.30,.10]])
    z=r.log().repeat(2,1)
    out=torch.zeros(4,4)
    for i in range(4200):
        proposal=torch.multinomial(q,1,generator=g).flatten()
        block,rows=sampled_block(z,proposal,q,0.,(3,),generator=g,return_distribution=True)
        accepted,token=outer_check(p.log(),rows[:1],block[:1],delta,(3,),generator=g)
        assert accepted == int(block[0]==token[0])
        out[int(block[0]),int(token[0])]+=1
    joint=out/out.sum()
    want=relaxed_law(p,r,delta,(3,))
    assert (joint.sum(1)-r).abs().max()<.034
    assert (joint.sum(0)-want).abs().max()<.034
    assert abs(float(joint.trace()-torch.minimum(want,r).sum()))<.032
    assert want[0,3]==p[0,3]
    with pytest.raises(AssertionError):
        sampled_block(z,proposal,q,1.,(3,),generator=g,return_distribution=True)


@pytest.mark.parametrize("k",[10,16])
def test_nested_cache(k,monkeypatch):
    monkeypatch.setenv("STEVE_T1","1")
    monkeypatch.setenv("STEVE_FULL_DRAFT","1")
    monkeypatch.setenv("STEVE_CHECK","1")
    e=Extension("hier",0.,k)
    e.draft_rows=DraftRows(torch.zeros(19,2),k)
    e.stops=(18,)
    e.inner_trace=[]
    g=torch.Generator().manual_seed(129)
    for size in (64,32,13,1):
        expected=[]
        while len(expected)<size:
            d=e.draft_rows.draw(torch.randn(k-1,19,generator=g),g)
            z=torch.randn(k,19,generator=g)
            kw=dict(next_token_logits=z,bs=1,candidates=torch.cat([torch.tensor([7]),d]),
                    sampling_info=SimpleNamespace(is_all_greedy=False))
            e.block(kw)
            emitted=kw["target_predict"].flatten()
            n=int((emitted[:-1]==d).int().cumprod(0).sum())+1
            e.after_block((None, torch.tensor([n]),None,emitted))
            take=min(size-len(expected),n)
            e.append(len(expected),take,64,"cpu")
            expected.extend(z.softmax(-1)[:take])
        assert torch.equal(e.cache[:size],torch.stack(expected))
        assert len(e.inner_trace)>0
        e.inner_trace.clear()
    monkeypatch.setenv("STEVE_REQUEST_BUDGET","2")
    with pytest.raises(AssertionError):
        Extension("hier",0.,k)


@pytest.mark.parametrize("model",["qwen3_8b","llama31_8b"])
def test_inner_configs(model):
    from .inner_suite import parse, plan, STAGES
    from .run_arm import arguments, configure
    for stage in STAGES:
        a=parse([stage,"--model",model,"--root","runs/"+stage,"--dry"])
        for name,argv in plan(a):
            x=arguments(argv)
            cmd,env,role,cfg=configure(x,check=False)
            assert env["STEVE_T1"]=="1" and role=="inner"
            assert (env.get("STEVE_FULL_DRAFT")=="1")==name.startswith("inner")
            assert env["TINYML_HIER_BUFFER"]==("32" if name.endswith("0") else "64")
            assert any("drafter-int4" in str(item) for item in cmd)
