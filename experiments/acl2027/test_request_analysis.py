"""Regression tests on the published estimands, including hidden whole-answer routing."""
import json
import math
import numpy as np
import pytest
from .request_analysis import compare, est_mix, replay_rows


def test_mixture_exact_enumeration():
    p = np.array([.01, .3, .15, .54])
    q = np.array([.999, .00001, .00095, .00004])
    for a in [.05, math.exp(-2), .2, .9]:
        terms = np.asarray([est_mix(math.log(y/x), a) for x,y in zip(p,q)])
        assert np.allclose(terms, np.log(p / (a*p + (1-a)*q)))
        assert (terms<0).any(), "must not clamp negative observed log likelihood ratios"
        assert (p @ terms) < -math.log(a)
        assert est_mix(-1e8, a) == pytest.approx(-math.log(a))
        assert est_mix(1e8, a) == pytest.approx(-1e8 - math.log1p(-a))


def test_reference_one_token(tmp_path):
    ref = {"p":dict(token_ids=[4])}
    row = dict(prompt_id="p", rid="a", n=1, token_ids=[4])
    with (tmp_path/"records.jsonl").open("w") as fp:
        fp.write(json.dumps(row)+"\n")
    diag = dict(rid="a", start=0, n=1, prefill=True, sums={"r":[0.], "s1.0":[0.]})
    path = tmp_path/"diagnostics.jsonl"
    path.write_text(json.dumps(diag)+"\n")
    metrics = dict(replay_rows(tmp_path,"shared",ref))["p"]
    assert metrics["sb"]["kl"]==metrics["sb5"]["kl"]==0.
    path.write_text("")
    assert dict(replay_rows(tmp_path,"d4kl",ref))["p"]["d4"]["kl"]==0.
    with pytest.raises(AssertionError):
        list(replay_rows(tmp_path,"shared",ref))
    with pytest.raises(AssertionError):
        list(replay_rows(tmp_path,"d4kl",{"p":dict(token_ids=[3])}))


def test_paired_weighting_and_coverage():
    rows=[]
    for seed in (17,43):
        for i,task in enumerate(("mbpp", "mbpp","chat")):
            for tag in ("s1", "direct1"):
                row=dict(seed=seed, model="llama", method=tag, task=task, prompt_id=str(i),
                         tokens=(100,1000,10)[i], seconds=(1,7,2)[i]*(1 if tag=="s1" else 2),
                         checks=7, kl=.4 if tag=="s1" else .9)
                if task != "chat":
                    row["accuracy"]=int(tag=="s1" and seed==17)
                rows.append(row)
    summary,pairs=compare(rows,draws=400)
    s=next(x for x in summary if x["method"]=="s1" and x["task"]=="all")
    assert s["tps"]==pytest.approx(111.) and "accuracy" not in s
    assert s["prompts"]==3 and s["seed_set"]=="17/43"
    metrics={(r["task"],r["metric"]):r for r in pairs if r["method"]=="s1" and r["ref"]=="direct1"}
    for key,val in [(("all","speed"),2.),(("all","kl_diff"),-.5),(("graded","accuracy_pp"),50.)]:
        for col in ("value","lo","hi"):assert metrics[key][col]==pytest.approx(val)
    _,partial=compare([x for x in rows if x["method"]!="direct1" or x["seed"]==43],draws=10)
    assert all(x["ref"]=="self" for x in partial)
    with pytest.raises(AssertionError):
        compare(rows[:-1],draws=10)
