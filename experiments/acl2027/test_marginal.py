"""Compare an online filter to enumeration without merging equal-output latent paths."""
import copy
from collections import defaultdict
import math
import numpy as np
import pytest
import torch

from .run_arm import arguments, configure
from tinyml_sglang.marginal import Marginal
from tinyml_sglang.sampling import relaxed_law, direct_law


def laws(history, k):
    seed=int("1"+"".join(map(str,history)),3)
    rng=np.random.default_rng(seed)
    p=torch.tensor(rng.dirichlet([1.,.7,.4]),dtype=torch.double)
    q=torch.tensor(rng.dirichlet([.8,1.,.3],size=k-1),dtype=torch.double)
    return p,q


@pytest.mark.parametrize("k,delta",[(2,0.),(2,1.),(3,.5),(3,1.),(4,1.)])
def test_marginalization(k,delta):
    # 2 is a stop token. Enumerate paths where y may follow either an
    # accepted proposal or an independently sampled residual correction.
    sums=defaultdict(float)
    def visit(prefix, queue, prob):
        if not prob:return
        sums[prefix]+=prob
        if len(prefix)==5 or prefix[-1:]==(2,):return
        p,fresh=laws(prefix,k)
        if queue is None:queue=fresh
        if not len(queue):
            for j in range(3):visit(prefix+(j,),None,prob*float(p[j]))
            return
        q=queue[0]
        s=relaxed_law(p[None],q[None],delta,(2,))[0]
        for j in range(3):
            visit(prefix+(j,),queue[1:],prob*float(min(q[j],s[j])))
            visit(prefix+(j,),None,prob*max(float(s[j]-q[j]),0.))
    visit((),None,1.)
    assert sum(v for u,v in sums.items() if len(u)==5 or u[-1:]==(2,))==pytest.approx(1.)
    exact=cond=total=0.
    def trace(prefix, state, prob, queue):
        nonlocal exact,cond,total
        if len(prefix)==5 or prefix[-1:]==(2,):
            exact+=prob*math.log(prob/sums[prefix])
            total+=prob
            return
        p,new=laws(prefix,k)
        if queue is None:queue=new
        if len(queue):
            candidate=queue[0].argmax().view(1)
            reference=direct_law(p.expand(2,-1),candidate,delta,(2,))[0]
        else:
            reference=p
        for j in range(3):
            nxt=copy.deepcopy(state)
            m,b,d=nxt.advance(p,new,j)
            assert torch.allclose(d,reference,atol=1.e-13,rtol=0.)
            assert float(m[j])==pytest.approx(sums[prefix+(j,)]/sums[prefix],abs=1.e-13)
            if j==0:
                cost=p@(p.log()-m.log())
                assert cost<=b+1.e-12
                cond+=prob*float(cost)
            tail=queue[1:] if len(queue) and j==int(candidate) else None
            trace(prefix+(j,),nxt,prob*float(p[j]),tail)
    trace((),Marginal(k,(2,),delta=delta,audit=True),1.,None)
    assert total==pytest.approx(1.)
    assert cond==pytest.approx(exact,abs=1.e-11)
    if delta==0:assert abs(exact)<1.e-10


def test_capture_buffer_and_flags(tmp_path):
    gen=torch.Generator().manual_seed(410)
    q=torch.empty((9,44))
    a,b=Marginal(10,(3,),audit=True),Marginal(10,(3,),audit=True)
    for i in range(40):
        q.copy_(torch.randn(q.shape,generator=gen).softmax(-1))
        z=torch.randn((44,),generator=gen)
        x=a.score(z,q,i)
        assert x==b.score(z,q.clone(),i)
        assert x["sums"]["full"][0]<=x["conditional_bound"]+1.e-12
        assert len(x["sums"]["point"])==3 and x["n"]==1
    cmd=["--out",str(tmp_path),"--arm","direct_d1","--panel","standard","--temp","0","--marginal"]
    with pytest.raises(SystemExit):arguments(cmd)
    x=arguments(cmd+["--kl","--teacher","ref.jsonl"])
    _,env,*_=configure(x,check=False)
    assert env["STEVE_MARGINAL"]=="1" and "STEVE_FULL_DRAFT" not in env and "STEVE_T1" not in env
    with pytest.raises(SystemExit):arguments(cmd+["--kl","--teacher","t","--draft4"])
