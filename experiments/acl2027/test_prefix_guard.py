"""Stopped likelihood processes, full paths and posterior mixture control."""
import math
import numpy as np
import pytest
import torch
from tinyml_sglang.prefix_guard import PrefixGuard, ROUNDING
from tinyml_sglang.sampling import relaxed_law,direct_law,outer_check,block_draw
from tinyml_sglang.acl_diagnostics import score


@pytest.mark.parametrize("bonus",[False,True])
@pytest.mark.parametrize("budget",[1.0001,1.2,2.,3.,100.])
def test_exclusive_scan(bonus,budget):
    g=torch.Generator().manual_seed(2412)
    # Each correction replaces the last reached token. The remaining
    # candidates may cross the threshold but must have no effect on the state.
    for seed in range(5):
        guard=PrefixGuard(budget,1.,"cpu",True)
        running=0.
        for i in range(12):
            length=9+i
            p=torch.randn((length,8),generator=g,dtype=torch.float64).softmax(-1)
            q=torch.randn((length,8),generator=g,dtype=torch.float64).softmax(-1)
            s=relaxed_law(p,q,1.,(7,))
            if bonus:s[-1]=p[-1]
            cand=torch.randint(0,8,(length-int(bonus),),generator=g)
            actual=torch.randint(0,8,(length,),generator=g)
            n=(i*3+seed*7)%length+1
            actual[:n-1]=cand[:n-1]
            if n<length:
                actual[n:]=-99
            probs=guard.plan(p,s,cand)
            for j in range(n):
                law=p[j] if abs(running)>=budget-1.-ROUNDING else s[j]
                assert torch.equal(probs[j],law)
                running+=float((law[actual[j]]/p[j,actual[j]]).log())
                assert abs(running)<=budget
            guard.commit(torch.tensor(n) if bonus else n,actual)
            assert abs(float(guard.score)-running)<1.e-10
            assert guard.closed()==(abs(running)>=budget-1.-ROUNDING)


def test_suffix_cannot_set_previous_law():
    p=torch.tensor([[.5,.25,.25]]*4)
    s=torch.tensor([[.25,.5,.25]]*4)
    guard=PrefixGuard(1.5,1.,"cpu",True)
    cand=torch.tensor([0,1,1,1])
    q=guard.plan(p,s,cand)
    assert torch.equal(q[0],s[0])
    assert torch.equal(q[1:],p[1:])
    guard.commit(1,torch.tensor([2,2,2,2]))
    assert not guard.closed() and float(guard.score)==0.
    q=guard.plan(p,s,cand)
    guard.commit(1,torch.tensor([1,2,2,2]))
    assert guard.closed() and float(guard.score)==pytest.approx(math.log(2.))


@pytest.mark.parametrize("direct",[False,True])
def test_score_and_posterior(direct,monkeypatch):
    monkeypatch.setenv("STEVE_SCORE_REPLAY","1")
    g=torch.Generator().manual_seed(42)
    a,b=torch.randn(2,26,7,generator=g)
    ids=torch.randint(0,7,(26,),generator=g)
    draft=b.argmax(-1)
    draft[3::4]=-1
    p=a.double().softmax(-1)
    if direct:
        law=direct_law(torch.cat((p,p[-1:])),draft.clamp_min(0),1.,(5,6))[:-1]
        law[draft<0]=p[draft<0]
    else:
        law=relaxed_law(p,b.double().softmax(-1),1.,(5,6))
    balance={}
    ll=0.
    for s,e in [(0,1),(1,8),(8,25),(25,26)]:
        kw=dict(draft=draft[s:e]) if direct else dict(replica_logits=b[s:e])
        rec=score(a[s:e],ids[s:e],(5,6),balances=balance,**kw)
        for j,t in enumerate(range(s,e)):
            m=math.exp(-2)*p[t]+(1-math.exp(-2))*math.exp(ll)*law[t]
            m/=m.sum()
            assert rec["mix_cost"][j]==pytest.approx(float((p[t]*(p[t]/m).log()).sum()),abs=1.e-11)
            d=float((law[t,ids[t]]/p[t,ids[t]]).log())
            assert d==pytest.approx(rec["step_lr"][j],abs=1.e-12)
            ll+=d
    assert balance["logodds"]==pytest.approx(ll,abs=1e-12)


@pytest.mark.parametrize("limit",[1.0001,1.2,1.8,2.,4.])
def test_terminal_laws(limit):
    # Scores are checked against normalized *terminal* probabilities,
    # independently of windowing or of the local acquisition of the score.
    rng=np.random.default_rng(77)
    alpha=np.exp(-limit)
    terminal=[]
    def visit(n,P,S,G,Z,mc,gc):
        p,q=rng.dirichlet([.9,.7,1.4,.7],size=2)
        s=relaxed_law(torch.tensor(p)[None],torch.tensor(q)[None],1.,(3,))[0].numpy()
        g=p if abs(Z)>=limit-1-ROUNDING else s
        mass=alpha*P+(1.-alpha)*S
        mix=(alpha*P*p+(1.-alpha)*S*s)/mass
        mc+=np.sum(p*np.log(p/mix))
        gc+=np.sum(p*np.log(p/g))
        assert np.max(np.abs(np.log(mix/p)))<=1.+1.e-12
        assert abs(mix[3]-p[3])<1e-12
        for j in range(4):
            z=Z+np.log(g[j]/p[j])
            assert abs(z)<=limit+1e-10
            if n==4 or j==3:
                terminal.append([P*p[j],S*s[j],G*g[j],mc,gc])
            else:
                visit(n+1,P*p[j],S*s[j],G*g[j],z,mc,gc)
    visit(0,1.,1.,1.,0.,0.,0.)
    P,S,G,m,g=np.array(terminal).T
    mix=alpha*P+(1-alpha)*S
    assert len(P)==364 and np.allclose([P.sum(),G.sum(),mix.sum()],1.)
    assert np.abs(np.log(P/G)).max()<=limit+1e-9
    assert np.max(np.log(P/mix))<=limit+1.e-10
    assert P@g==pytest.approx(np.sum(P*np.log(P/G)))
    assert P@m==pytest.approx(np.sum(P*np.log(P/mix)))
    assert P@g <= limit*np.tanh(limit/2.)+1.e-10
