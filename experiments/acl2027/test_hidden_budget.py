"""Verify KL accounting with unobserved draft-block boundaries and budgets.

Use the same token-given-state law as the sampled proposal control.  The
augmented BF16 reference emits p, then draws the same state transition as
the decoder conditional on that token.  Integrating over these augmented
histories must recover the ordinary BF16 law.
"""
from collections import defaultdict, Counter
import math
import numpy as np
import pytest

from .reverse_budget import constant


def kl(p,q):
    return math.fsum(p*np.log(p/q))


def step_distribution(p,q,delta,credit):
    # Treat the last coordinate as a stop symbol.
    u=np.minimum(np.maximum(q-p,0.),np.expm1(delta)*p)
    v=np.minimum(np.maximum(p-q,0.),-np.expm1(-delta)*p)
    u[-1]=v[-1]=0.
    m=min(u.sum(),v.sum())
    s=p+m*(u/u.sum()-v/v.sum()) if m else p.copy()
    charge=max(0.,kl(p,s))
    alpha=min(1.,credit/charge) if charge else 1.
    z=p+alpha*(s-p)
    assert kl(p,z)<=alpha*charge+1.e-13
    assert z[-1]==p[-1]
    return z,max(0.,credit-charge)


@pytest.mark.parametrize("width,delta,credit",[(2,1.,.04),(3,.35,.02),(4,1.,.1),(3,1.,.5),(4,1.,.3),(3,.35,.06)])
def test_hidden_cost_augmentation(width,delta,credit):
    def laws(prefix):
        key=int("1"+"".join(map(str,prefix)),3)
        rnd=np.random.default_rng(4050+key)
        return (rnd.dirichlet([.8,1.2,.4]),rnd.dirichlet([.8,.9,.3],size=width-1))
    cache={}
    target={}
    def register(prefix,mass):
        if len(prefix)==6 or prefix[-1:]==(2,):
            target[prefix]=mass
            return
        p,drafts=laws(prefix)
        cache[prefix]=p,drafts
        for y,x in enumerate(p):
            register(prefix+(y,),mass*x)
    register((),1.)
    obs=defaultdict(lambda:np.zeros(2))
    hidden=defaultdict(set)
    leaves=[]
    calls=Counter()
    def visit(prefix,age,remaining,ref,dec,k,h):
        assert k<=credit+1.e-10 and h<=constant(delta)*k+1.e-10
        if len(prefix)==6 or prefix[-1:]==(2,):
            obs[prefix]+=np.array([ref,dec])
            leaves.append((ref,dec,k,h))
            return
        hidden[prefix,age].add(round(remaining,9))
        p=cache[prefix][0]
        if age==width-1:
            calls["bonus"]+=1
            for y,x in enumerate(p):
                visit(prefix+(y,),0,remaining,ref*x,dec*x,k,h)
            return
        q=cache[prefix[:len(prefix)-age]][1][age]
        s,b=step_distribution(p,q,delta,remaining)
        k+=kl(p,s)
        h+=kl(s,p)
        assert abs(np.log(s/p)).max()<=delta+1.e-11
        for y in range(len(p)):
            keep=min(s[y],q[y])
            for new_age,a in ((age+1,keep),(0,s[y]-keep)):
                if a<=0:continue
                calls["accepted" if new_age else "corrected"]+=1
                # The state update given the emitted token has identical
                # probability a/s[y] in both augmented path distributions.
                visit(prefix+(y,),new_age,b,ref*p[y]*(a/s[y]),dec*a,k,h)
    visit((),0,credit,1.,1.,0.,0.)
    assert all(calls[t]>0 for t in ("bonus","accepted","corrected"))
    # Small budgets may run out before there are two possible balances.
    if credit>=.3 or width==2 or (width==3 and credit>=.06):
        assert max(map(len,hidden.values()))>=2
    p,q,k,h=np.asarray(leaves).T
    assert p.sum()==pytest.approx(1.) and q.sum()==pytest.approx(1.)
    assert kl(p,q)==pytest.approx(p@k,abs=1.e-12)
    assert kl(q,p)==pytest.approx(q@h,abs=1.e-12)
    P,Q=np.array([obs[x] for x in target]).T
    assert np.allclose(P,list(target.values()),atol=1.e-13,rtol=0)
    assert kl(P,Q)<kl(p,q)<=credit+1.e-10
    assert kl(Q,P)<kl(q,p)<=credit*constant(delta)+1.e-10
