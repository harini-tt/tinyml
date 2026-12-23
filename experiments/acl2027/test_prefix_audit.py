import math
import pytest
import numpy as np

from .prefix_audit import analyze, contributions
from .followup import score_path


def test_stopping_trees():
    # Terminal symbol 2 gets the exact target probability. All branches
    # have overlapping support, and the first position is a common draw.
    rows=[]
    def visit(P,G,z,k):
        closed = abs(math.log(G/P))>=1.-2e-6
        p=np.array([.32,.48,.20])
        s=np.array([.62,.18,.20]) if len(z)%2 else np.array([.12,.68,.20])
        u=p if closed else s
        for j in range(3):
            q,t=P*p[j],G*u[j]
            zz=z+[math.log(s[j]/p[j])]
            kk=k+[p@np.log(p/s)]
            if j==2 or len(z)==6:
                g,_=score_path(zz,kk,[0.]*len(zz))
                assert -g["sample_kl"]==pytest.approx(math.log(t/q),abs=1e-12)
                rows.append((q,t,g["kl"],contributions(-g["sample_kl"])))
            else:visit(q,t,zz,kk)
    visit(1.,1.,[0.],[0.])
    p,g,k=np.array([r[:3] for r in rows]).T
    assert p.sum()==pytest.approx(1.) and g.sum()==pytest.approx(1.)
    def exact(key):return sum(x*v[key] for x,_,_,v in rows)
    assert exact("weight")==pytest.approx(1.)
    assert exact("forward_check")==pytest.approx(p@np.log(p/g))
    assert exact("forward_check")==pytest.approx(p@k)
    assert exact("reverse")==pytest.approx(g@np.log(g/p))
    assert exact("total_variation")==pytest.approx(.5*np.abs(g-p).sum())


def test_paired_and_bad_inputs():
    data=[dict(model="qwen",seed=s,prompt_id=i,task="x",method=m,max_log_ratio=.5,
               sample_kl=.2*i,switch=0.,share_open=1.,kl=.2*i)
          for m in ("sg","dg") for s in (43,109) for i in range(3)]
    rows=analyze(data,100)
    assert len(rows)==18
    for row in rows:
        if row["method"]=="sg-dg": assert row["lo"]==row["hi"]==row["value"]==0
    for x in (-2.1,100,float("nan")):
        with pytest.raises(ValueError): contributions(x)
    for bad in [data[:-1],data+data[:1],[dict(r, switch=1.) for r in data]]:
        with pytest.raises(AssertionError):analyze(bad,100)
