"""Tests against a sorted active-set reference independent of the GPU bisection."""
import math
import os
import pytest
import torch

from tinyml_sglang.minimum_kl import law, audit
from tinyml_sglang.sampling import relaxed_law


def oracle(p, r, delta, stops):
    out = list(p)
    limits = [[max(0, min(sign*(y-x), sign*math.expm1(sign*delta)*x))
               if i not in stops else 0. for i,(x,y) in enumerate(zip(p, r))]
              for sign in (1, -1)]
    mass = min(map(sum, limits))
    for sign, bounds in zip((1, -1), limits):
        left = mass
        available = [i for i,b in enumerate(bounds) if b > 0]
        for i in sorted(available, key=lambda j: bounds[j]/p[j]):
            step = min(bounds[i], p[i]*left/sum(p[j] for j in available))
            out[i] += sign*step
            left -= step
            available.remove(i)
        assert abs(left)<1e-11
    return out


@pytest.mark.parametrize('delta', [0., 1e-6, .25, .5, 1., 2.])
@pytest.mark.parametrize('stops', [(), (0,), (1, 5)])
def test_minimum(delta, stops):
    gen = torch.Generator().manual_seed(581)
    p,r = (torch.randn(30, 12, dtype=torch.float64, generator=gen)*4).softmax(-1).chunk(2)
    out = law(p,r,delta,stops)
    truth = torch.tensor([oracle(x,y,delta,stops) for x,y in zip(p.tolist(),r.tolist())], dtype=p.dtype)
    torch.testing.assert_close(out,truth,atol=3e-12,rtol=0)
    assert torch.equal(law(p,p,delta,stops),p)
    assert torch.equal(law(p,r,delta,tuple(range(12))),p)


def test_frontier():
    device = os.getenv('ACL_TEST_DEVICE','cpu')
    g = torch.Generator().manual_seed(2550)
    for v in (4, 151936):
        p, r = (torch.randn(12,v,generator=g,dtype=torch.float64)*5).to(device).softmax(-1).chunk(2)
        result = audit(p,r,relaxed_law(p,r,1.,(0,)),(0,))
        assert result['max_retention_error'] < 2e-12 and len(result['costs'])==6
    p = torch.tensor([[.3,.2,.1,.4]], device=device, dtype=torch.float64)
    # Saturating the last token at the lower bound leaves freedom in the first two.
    r = torch.tensor([[.59,.21,.1,.1]], device=device, dtype=torch.float64)
    costs = audit(p,r,relaxed_law(p,r,1.,(2,)),(2,))['costs'][0]
    assert costs[2] < costs[0] and costs[3] < costs[1]


def test_replay(monkeypatch):
    from tinyml_sglang.acl_diagnostics import score
    x = torch.tensor([[.2,.7,.1],[.1,.4,.5],[.4,.2,.4]])
    y = torch.tensor([0,1,1])
    kw = dict(replica_logits=x.flip(-1))
    monkeypatch.setenv('STEVE_MINIMUM_KL','1')
    assert 'minimum_kl' not in score(x,y,(0,),**kw)
    sample = score(x,y,(0,),balances={2.:2.},**kw)
    assert len(sample['minimum_kl']['costs'])==3
    assert abs(sum(v[0] for v in sample['minimum_kl']['costs'])-sample['sums']['s1.0'][0])<1.e-12
