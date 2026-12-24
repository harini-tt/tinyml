import math

import numpy as np
import pytest

from .loop_analysis import GATES,TASKS,analyze,select
from .loop_sweep import names, GATES as RUN_GATES
from .run_arm import arguments


def test_gates_and_orders():
    assert GATES == RUN_GATES
    for choice in GATES:
        for phase in ("calibration","evaluation"):
            a,b = [names(phase, card, choice) for card in "ab"]
            assert len(a) == len(set(a)) and a == b[::-1]
            assert choice in a and "g050" in a
            if phase == "evaluation":
                assert {"exact","logged","one"} <= set(a)


def test_selection():
    def row(k,a,b):
        return dict(name=k, gate=GATES[k],seconds_a=a,seconds_b=b,score=math.sqrt(a*b))
    cal = [row(k,3,3) for k in GATES]
    assert select(cal) == 'g050'
    cal[0] = row("g025",1,8)
    assert select(cal) == 'g025'
    with pytest.raises(AssertionError):
        select(cal[:-1])


def test_logged_flag_constraint():
    base = ["--out","t","--panel","standard","--arm","direct_d0","--temp","0","--seed","17","--no-loop-log"]
    with pytest.raises(SystemExit):
        arguments(base)
    with pytest.raises(SystemExit):
        arguments(base + ["--loop-gate","1"])
    assert arguments(base+["--loop-gate","-0.25"]).no_loop_log


def test_cluster_pairs():
    rows = []
    for ds,n in TASKS.items():
        for i in range(n):
            for card in "ab":
                for m,seconds in (("g050",2),("one",3),("exact",1),("logged",2.1)):
                    rows.append(dict(key=f"{ds}/{i}",dataset=ds,card=card,method=m,
                                     seconds=seconds*(1+i)*(1 if card=="a" else 2),tokens=11,
                                     checks=2,passed=-1 if ds=="chat" else 1,bf16_match=1))
    summary,pairs = analyze(rows,"g050",draws=50)
    pooled = summary[0]
    assert pooled["n"] == 464 and pooled["graded"] == 384 and pooled["committed_per_check"] == 5
    assert np.allclose([pairs[0][k] for k in ("speedup","lower","upper")],2.)
    with pytest.raises(AssertionError):
        analyze(rows[:-1],"g050",draws=50)
    rows[-1]["checks"] += 1
    with pytest.raises(AssertionError):
        analyze(rows,"g050",draws=50)
