"""Independent probability and acceptance tests for the full DFlash control."""
from types import SimpleNamespace
import pytest
import torch
from tinyml_sglang.distribution_draft import DraftRows, sampled_block
from tinyml_sglang.kl_budget import Account
from tinyml_sglang.sampling import relaxed_law
from tinyml_sglang.draft_projection import CaptureSampler
from tinyml_sglang.acl_diagnostics import Extension


def test_capture_buffers():
    g = torch.Generator().manual_seed(1211)
    w = torch.randn(37, 12, generator=g)
    r = DraftRows(w, 16)
    sampler = CaptureSampler(SimpleNamespace(out=torch.zeros(15,dtype=torch.long),block_size=16),
                             lambda x: x @ w.T, rows=r)
    initial = (r.prob.data_ptr(),r.ids.data_ptr(),sampler.out.data_ptr())
    found = 0
    for _ in range(20):
        x = torch.randn((16,12),generator=g)
        sampler(x)
        assert torch.equal(sampler.out, r.ids)
        assert torch.allclose(r.prob,(x[1:]@w.T).softmax(-1))
        assert initial == (r.prob.data_ptr(),r.ids.data_ptr(),sampler.out.data_ptr())
        found += int((r.prob.argmax(-1)!=sampler.out).sum())
    assert found > 0
    with pytest.raises(ValueError):
        r.draw(torch.zeros(5, 37))


@pytest.mark.parametrize("delta,budget",[(0.,None),(1.,None),(1.,0.),(1.,.0001),(1.,1.)])
def test_sampled_law(delta,budget):
    # First-row Monte Carlo for the full synchronous implementation, not a
    # vectorized imitation. Also test the bonus or the first residual on CPU.
    g = torch.Generator().manual_seed(883)
    p = torch.tensor([[.47,.17,.36],[.1,.65,.25],[.4,.4,.2]])
    q = torch.tensor([[.14,.54,.32],[.4,.1,.5]])
    target = relaxed_law(p[:2],q,delta,(2,))
    if budget is not None:
        target = Account(budget,"cpu").plan(p[:2],target)
    bins = torch.zeros(3,3)
    miss = [0,0,0]
    for i in range(3300):
        d = torch.multinomial(q,1,generator=g)[:,0]
        a = Account(budget,"cpu",i<8) if budget is not None else None
        pred = sampled_block(p.log(),d,q,delta,(2,),generator=g,account=a,audit=i<8)
        n = int((pred[:-1]==d).int().cumprod(0).sum())
        miss[n] += 1
        bins[d[0],pred[0]] += 1
        assert n==2 or q[n,pred[n]] < target[n,pred[n]]
        if a:
            a.commit(torch.tensor(n+1))
            assert a.balance >= 0 and a.partial <= 1
    assert min(miss) > 0
    assert torch.allclose(bins.sum(0)/bins.sum(),target[0],atol=.031)
    assert abs(bins.trace()/bins.sum()-torch.minimum(target[0],q[0]).sum())<.03


def test_cap_trigger(monkeypatch):
    monkeypatch.setenv("STEVE_T1","1")
    monkeypatch.setenv("STEVE_REQUEST_BUDGET",".01")
    monkeypatch.setenv("STEVE_ADAPTIVE","1")
    e=Extension("hier",0.,16)
    e.account=Account(.01,"cpu")
    p=torch.tensor([[.5,.5]])
    e.account.plan(p,torch.tensor([[.7,.3]]))
    assert e.active_cap(64)==64
    e.account.commit(1)
    assert e.active_cap(64)==32


def test_certain_paths():
    q=torch.eye(3)
    d=torch.arange(3)
    for missed in range(4):
        logits=torch.cat([q,q[:1]]).log()
        if missed<3:
            logits[missed]=q[(missed+1)%3].log()
        pred=sampled_block(logits,d,q,0.,audit=True)
        assert torch.equal(pred[:missed],d[:missed])
        assert int(pred[missed]) == (0 if missed==3 else (missed+1)%3)


@pytest.mark.parametrize("model",["qwen3_8b","llama31_8b"])
def test_challenge(model):
    from .challenge_suite import parse, plan
    from .run_arm import arguments, configure
    for stage in ["xsmoke","challenge","xpilot"]+(["paired"] if model=="llama31_8b" else []):
        a=parse([stage,"--model",model,"--root","runs/"+stage,"--dry"])
        for key, cli in plan(a):
            x=arguments(cli)
            argv,env,role,cfg=configure(x,check=False)
            assert (env.get("STEVE_FULL_DRAFT")=="1") == key.startswith("fd")
            assert (env.get("STEVE_REQUEST_BUDGET") is not None) == x.shortcut
            assert (env.get("STEVE_T1")=="1") == (not key.startswith("screen") and not key.endswith("log"))
            if key in ("adapt","at"):
                assert env["STEVE_ADAPTIVE"]=="1" and env["TINYML_HIER_BUFFER"]=="64"
            if key in ("s32","st"):
                assert env["TINYML_HIER_BUFFER"]=="32"
