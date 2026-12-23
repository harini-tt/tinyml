import math
import numpy as np
import pytest

from .followup import score_path


@pytest.mark.parametrize("eps",[-1.13e-16,1.11e-16])
def test_mixture_prefill_is_common_despite_rounding(eps):
    assert score_path([0.],[0.],[eps])[1]["kl"]==0.
    assert score_path([0.,.1],[0.,.1],[eps,.07])[1]["kl"]==.07
    with pytest.raises(AssertionError):
        score_path([0.],[0.],[1.e-6])


def test_prefix_switch_includes_first_crossing():
    # A discarded future position could re-enter the interval. The switch
    # is permanent, including on the exact threshold.
    g,q=score_path([0.,.9,.11,-.9],[0.,.14,.04,.1],[0.,.1,.03,.08])
    assert g["kl"]==pytest.approx(.18)
    assert g["max_log_ratio"]==pytest.approx(1.01)
    assert g["sample_kl"]==pytest.approx(-1.01)
    assert g["switch"]==1 and g["share_open"]==.75
    assert q["kl"]==pytest.approx(.21)
    assert q["sample_kl"]==pytest.approx(-math.log(math.exp(-2)+(1-math.exp(-2))*math.exp(.11)))
    g,q=score_path([0.],[0.],[0.])
    assert g["switch"]==0. and g["kl"]==q["kl"]==0.


def test_path_estimates_on_full_binary_tree():
    # Explicitly multiply terminal probabilities and compare their KL with
    # both replay estimates. The test reaches positive and negative barriers.
    rows=[]
    def visit(P,S,G,z,k,c):
        if len(z)==7:
            g,m=score_path(z,k,c)
            rows.append([P,S,G,g["kl"],g["sample_kl"],m["kl"],m["sample_kl"]])
            return
        p=np.array([.4,.6])
        s=np.array([.76,.24])
        t=math.exp(-2)
        mixed=(P*t*p+S*(1-t)*s)/(P*t+S*(1-t))
        guard=p if abs(math.log(G/P))>=1.-2.e-6 else s
        for i in range(2):
            visit(P*p[i],S*s[i],G*guard[i],z+[math.log(s[i]/p[i])],
                  k+[p@np.log(p/s)],c+[p@np.log(p/mixed)])
    visit(1.,1.,1.,[0.],[0.],[0.])
    P,S,G,g1,g2,m1,m2=np.array(rows).T
    assert abs(np.log(G/P)).max()<=2.
    for v in (g1,g2):
        assert P@v==pytest.approx(P@np.log(P/G))
    for v in (m1,m2):
        assert P@v==pytest.approx(P@np.log(P/(math.exp(-2)*P+(1-math.exp(-2))*S)))


def test_path_invariants():
    with pytest.raises(AssertionError):
        score_path([0.,1.1],[0.,.1],[0.,.04])
    with pytest.raises(AssertionError):
        score_path([0.,.3],[0.,.04],[0.,.1])
    with pytest.raises(AssertionError):
        score_path([.03],[.02],[.01])
