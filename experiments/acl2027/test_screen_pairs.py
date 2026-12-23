import pytest
from .screen_pairs import pair, classify


def batch():
    # The two decisions differ in opposite directions, on the same prefixes.
    return dict(start=1,accepted=1,raw=[1,4,2],replica=[2,5,9],target=[3,6,9],
                raw_gap=[1.01,.1,1.],replica_gap=[1.,4.,0.])


def test_screened_correction_and_tail():
    q=dict(token_ids=[0,2,6],n=3)
    result=pair(q,[batch()],{9},1)
    for select,count in (("reached",2),("submitted",3)):
        x=result[select]
        assert x["n"]==count
        assert x["both_strict"]==2
        assert x["strict_fixed"]==x["strict_induced"]==1
        assert x["raw_stop"]==count-2
        assert x["replica_hit"]==count-2
    with pytest.raises(AssertionError):
        pair(q,[batch()],{9},0)
    with pytest.raises(AssertionError):
        pair(dict(q,token_ids=[0,2,5]),[batch()],{9},1)


def test_screened_prefill_only():
    q=dict(token_ids=[0],n=1)
    assert pair(q,[],{9},1)["reached"]["n"]==0


def test_screened_ties_and_bonus():
    row=dict(token_ids=[0,1,6],n=3)
    step=dict(start=1,accepted=2,raw=[2,-1],replica=[1,6],target=[1,6],
              raw_gap=[0.,14.],replica_gap=[0.,0.])
    a=pair(row,[step],{9},0)["reached"]
    assert a["raw_tie"]==1 and a["n"]==1 and a["bonus"]==1
    assert classify(6,9,0.,{9})=="stop" and classify(9,9,0.,{9})=="hit"
    with pytest.raises(AssertionError):
        pair(row,[dict(step,start=2)],{9},0)
