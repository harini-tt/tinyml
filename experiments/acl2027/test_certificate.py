"""Exact enumeration checks the chain rule against terminal laws."""
import math
import numpy as np
import pytest
from .certificate import bracket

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
