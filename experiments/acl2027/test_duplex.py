import itertools
import math
import numpy as np
import pytest
import torch
from tinyml_sglang.duplex import score_path_rows
from tinyml_sglang.acl_diagnostics import score
from .run_arm import arguments, configure


def test_route_kl():
    # Both route-conditioned expectations must be weighted by the *prior*
    # after evaluating each path with the *posterior* at every prefix.
    rng=np.random.default_rng(109)
    p,r=[torch.tensor(rng.dirichlet([1.1,.4,.9],size=4),dtype=torch.double) for _ in range(2)]
    results=[]
    for seq in itertools.product(range(3), repeat=4):
        y=torch.tensor(seq)[:,None]
        pp=p.gather(1,y).prod().item()
        rr=r.gather(1,y).prod().item()
        m=.2*pp+.8*rr
        state={}
        total=np.zeros(7)
        for a,b in [(0,1),(1,3),(3,4)]:
            x=score_path_rows(p[a:b],y[a:b],(2,),state,replica_logits=r[a:b].log(),native=True)
            total+=x["duplex"]["mix20"]
        assert total[-1]==pytest.approx(math.log(m/pp))
        assert x["evidence"]==pytest.approx(math.log(rr/pp))
        results.append([pp,rr,m,*total[:2]])
    P,R,M,f,g=np.asarray(results).T
    assert P@f==pytest.approx(P@np.log(P/M))
    assert M@g==pytest.approx(M@np.log(M/P))
    gain=.8*(R@np.log(R/P))-M@g
    assert 0<gain<-.2*math.log(.2)-.8*math.log(.8)
    assert gain==pytest.approx(.2*(P@np.log(P/M))+.8*(R@np.log(R/M)))


@pytest.mark.parametrize("direct",[False,True])
def test_consistency(direct,monkeypatch,tmp_path):
    g=torch.Generator().manual_seed(103)
    z=torch.randn(30,19,generator=g)
    ids=z.argmax(-1)
    arm="direct_d1" if direct else "hier_d1"
    params=dict(draft=ids.clone()) if direct else dict(replica_logits=torch.randn(30,19,generator=g))
    if direct:params["draft"][::6]=-1
    old=score(z,ids,(1,2),**params)
    x=arguments(["--panel","standard","--temp","0","--out",str(tmp_path),"--arm",arm,
                 "--kl","--duplex","--teacher","reference.jsonl"])
    _,env,*_=configure(x,check=False)
    assert env["STEVE_DUPLEX"]=="slack"
    monkeypatch.setenv("STEVE_DUPLEX","slack")
    new=score(z,ids,(1,2),balances={},**params)
    assert new["sums"]["law"]==pytest.approx(old["sums"]["d1.0" if direct else "s1.0"])
    assert new["duplex"]["law"][3:6]==[0.]*3


@pytest.mark.parametrize("a",[.2,math.exp(-2.),.5])
def test_end_to_end_tv_and_information(a):
    from .duplex_results import answer_tv, routing_information
    # Ragged paths and likelihood ratios in both tails.
    p=np.asarray([.1,.2,.3,1e-200,.4])
    q=np.asarray([.6,.1,.2,.1,1e-200])
    m=a*p+(1.-a)*q
    logs=np.log(q)-np.log(p)
    expected=.5*np.abs(q-p).sum()
    out=np.zeros(3)
    info=0.
    for i,j in itertools.product(range(5),repeat=2):
        out+=p[i]*q[j]*np.asarray(list(answer_tv(logs[i],logs[j]).values()))
        info+=p[i]*q[j]*routing_information(logs[i],logs[j],a)
    np.testing.assert_allclose(out,np.full(3,expected),rtol=1e-12)
    assert info==pytest.approx(a*p@np.log(p/m)+(1.-a)*q@np.log(q/m))
    assert (1.-a)*q@logs-info==pytest.approx(m@np.log(m/p))
    assert (1.-a)*expected==pytest.approx(.5*np.abs(p-m).sum())
