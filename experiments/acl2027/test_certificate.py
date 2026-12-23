"""Exact enumeration checks the chain rule against terminal laws."""
import math
import numpy as np
import pytest
from .certificate import bracket
from .reverse_budget import binary, constant


def test_transfer_instructions_contribute_time_and_divergence_without_grades():
    from .certificate import summary
    from .task_costs import compare
    rows = [
        dict(model="qwen", task=task, seed="2027", prompt_id=f"{task}/{i}",
             method=k, seconds=1., prompt_tokens=10, tokens=123, ref_n=110, kl=.3)
        for task, count in [("gsm8k",128),("mbpp",128),("alpaca",80)]
        for i in range(count) for k in ["s1","sb"]
    ]
    expected = dict(gsm8k=128,mbpp=128,alpaca=80,graded=256,all=336)
    assert {r["task"]:r["samples"] for r in summary(rows)} == expected
    assert {r["task"]:r["prompts"] for r in compare(rows,"s1","sb")} == expected

def divergence(p,q):
    return (p*np.log(p/q)).sum()

@pytest.mark.parametrize("pad",[0.,2e-6])
@pytest.mark.parametrize("delta",[0.,.2,1.,3.])
@pytest.mark.parametrize("B",[0.,1.e-6,.03,.1,1.,2.])
def test_paths(pad,delta,B):
    g=np.random.default_rng(212)
    leaves=[]
    def step(depth,P,S,U,b,K,C):
        p,r=g.dirichlet([.65,.9,1.4,.45],size=2)
        gain=np.minimum(np.maximum(r-p,0),p*np.expm1(delta))
        loss=np.minimum(np.maximum(p-r,0),-p*np.expm1(-delta))
        gain[3]=loss[3]=0.
        m=min(gain.sum(),loss.sum())
        s=p+m*(gain/gain.sum()-loss/loss.sum()) if m else p.copy()
        k=max(0.,divergence(p,s))
        charge=k+pad*(k>0.)
        a=min(1.,b/charge) if charge else 1.
        clipped=p+a*(s-p)
        assert np.allclose(clipped.sum(),1.) and clipped[3]==p[3]
        assert np.abs(np.log(clipped/p)).max()<=delta+1e-11
        for i in range(4):
            values=P*p[i],S*clipped[i],U*s[i]
            cost=K+k
            paid=C+divergence(p,clipped)
            if i==3 or depth>=4:
                low,high=bracket(cost,B,delta,depth+1,pad)
                assert low-1e-10<=paid<=high+1e-10
                leaves.append((*values,cost,paid,low,high))
            else:
                step(depth+1,*values,max(0.,b-charge),cost,paid)
    step(0,1.,1.,1.,B,0.,0.)
    assert len(leaves)==364
    p,c,s,cost,paid,lo,hi=np.asarray(leaves).T
    assert all(abs(x.sum()-1.)<1e-11 for x in (p,s,c))
    assert abs(divergence(p,c)-p@paid)<1.e-11
    assert abs(divergence(p,s)-p@cost)<1.e-11
    assert p@lo-1e-11<=divergence(p,c)<=p@hi+1e-11
    assert p@hi<=min(B,divergence(p,s))+1e-11
    # Weighting with the budgeted law instead of P is essential here.
    assert divergence(c,p) <= constant(delta)*(c@paid) + 1.e-11
    assert c@paid<=B+1.e-11


def test_crossing_gap():
    """Direct scalar extremum check. A whole trajectory contributes at most one crossing."""
    for delta in (1e-3,.01,.1,.5,1.,2.,4.,10.):
        for a in np.linspace(0,1,128):
            x=np.linspace(-delta,delta,121)
            z=np.log1p(a*np.expm1(x))-a*x
            assert z.min()>=-1.e-10 and z.max()<=delta*delta/8+1.e-10
    eps=1e-4
    assert (math.log1p(.5*math.expm1(eps))-eps/2)/eps**2>.124999
    with pytest.raises(ValueError): bracket(0.,-2.)


@pytest.mark.parametrize("delta",[.001,.1,.5,1.,2.])
def test_universal_reverse_factor_is_attainable(delta):
    B=2.
    x=1.e-9
    f,r=binary(delta,x)
    # Repeated independent draws use the full local move until the last
    # crossing.  Ignoring that single fractional draw gives a lower bound.
    n=math.floor(B/f)
    assert math.log((1.-x)/(1.-math.exp(delta)*x)) < delta
    assert f*n <= B+1.e-13
    assert constant(delta)-1.e-6 < r*n/B <= constant(delta)+1.e-8


def test_forward_floor_does_not_control_the_reverse():
    a = math.exp(-2.)
    q=np.array([.65,.35])
    p=np.array([.50,.50])
    assert np.abs(np.log(q/p)).max()<1.
    # Exact prefix conditionals for i.i.d. branches remain in the box.
    for n in (1,10,100,500):
        law = np.array([math.comb(n,i) for i in range(n+1)],float)
        grid = np.arange(n+1)
        base=law*(.5**n)
        alt=law*(q[0]**grid)*(q[1]**(n-grid))
        mix=a*base+(1-a)*alt
        entropy=-a*math.log(a)-(1-a)*math.log(1-a)
        assert divergence(base,mix)<=2.+1.e-12
        assert divergence(mix,base) >= (1-a)*n*divergence(q,p) - entropy - 1.e-12
    assert divergence(mix,base)>2.*constant(1.)


def test_ratio_at_zero():
    assert constant(0.)==1.
    assert abs(constant(1.)-1/(math.e-2.))<1.e-14
    with pytest.raises(ValueError):
        constant(-.2)
