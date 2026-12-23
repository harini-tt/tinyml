"""Stress the sharp sign and the stop correction of the forward-KL gain bound."""
import itertools
import math
import numpy as np
import pytest
import torch

from .gain_bound import certified, panel_counts
from tinyml_sglang.sampling import relaxed_law


def test_keep_replication_and_transfer_apart():
    assert sum(panel_counts(['17','43',109]).values()) == 464
    assert panel_counts(['2027']) == dict(gsm8k=128, mbpp=128, alpaca=80)
    for invalid in [[], [43,2027], [99]]:
        with pytest.raises(ValueError):
            panel_counts(invalid)


def stress(p,r,stop,d):
    s=relaxed_law(p,r,d,stop)
    assert torch.allclose(s.sum(-1),torch.ones_like(s[:,0]),atol=2e-13,rtol=0)
    a=(p*(s.log()-r.log())).sum(-1)
    q=.5*(s-r).abs().sum(-1)
    err=(p[:,stop]-r[:,stop]).abs().sum(-1)
    # Independent nonnegative terms of the exact identity before Pinsker.
    ratio=p/s
    lin=((1-ratio)*(r-s)).sum(-1)
    rem=(ratio*(s*(s.log()-r.log())+r-s)).sum(-1)
    assert torch.allclose(a,lin+rem,atol=2e-12,rtol=1e-12)
    assert torch.all(lin+1e-11>=-math.expm1(-d)*(q-err).clamp_min(0.))
    assert torch.all(rem+1e-11>=2*math.exp(-d)*q**2)
    assert (a+1e-10>=torch.tensor([certified(d,1,x,y) for x,y in zip(q.tolist(),err.tolist())],
                                   dtype=torch.float64)).all()
    assert float(a.sum())+1e-7 >= certified(d,len(p),float(q.sum()),float(err.sum()))


@pytest.mark.parametrize("d",[0.,1e-6,.1,.25,.5,1.,2.,8.])
def test_rational_and_peaked(d):
    # Exhaust all distinct ordered pairs, including equal-coordinate/tied cases.
    x=torch.tensor([v for v in itertools.product(range(1,10),repeat=3) if sum(v)==11],
                   dtype=torch.float64)/11
    p=x.repeat(len(x),1)
    r=x.repeat_interleave(len(x),0)
    for z in [[],[0],[1,2],[0,1,2]]:
        stress(p,r,z,d)
    gen=np.random.default_rng(422)
    p,r=[torch.tensor(gen.normal(0.,7.,size=(2048,31))).softmax(-1) for _ in range(2)]
    stress(p,r,[0,4,9],d)


def test_stop_subtraction_needed():
    p=torch.tensor([[.5,.5]],dtype=torch.float64)
    r=torch.tensor([[.501,.499]],dtype=torch.float64)
    s=relaxed_law(p,r,1.,(0,))
    assert torch.equal(s,p)
    actual=float((p*(s.log()-r.log())).sum())
    assert certified(1.,1,.001,0.)>actual
    assert certified(1.,1,.001,.001)<actual


def test_linear_constant_sharp_without_stops():
    # The upper ratio binds on a resource of vanishingly small mass.
    # x^2 is the small surplus over the feasible upward cap.
    x=1.e-4
    p=torch.tensor([[x,1.-x]],dtype=torch.float64)
    v=math.e*x+x*x
    r=torch.tensor([[v,1.-v]],dtype=torch.float64)
    s=relaxed_law(p,r,1.,())
    q=float((r-s).abs().sum()/2)
    improvement=float((p*(s.log()-r.log())).sum())
    assert 1-math.exp(-1)<=improvement/q <1-math.exp(-1)+3.e-4
