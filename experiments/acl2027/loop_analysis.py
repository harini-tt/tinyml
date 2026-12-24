"""Rebuild timing comparisons from paired, per-request rows on two L40S cards.

python -m experiments.acl2027.loop_analysis <directory containing calibration.csv and requests.csv>
No prompt text or generated code is needed. Intervals condition on the calibrated
choice and observed devices. The sampling unit is a prompt, stratified by task.
"""
import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np

TASKS = {"gsm8k":128, "humaneval":128, "mbpp":128, "chat":80}
GATES = {"g025":-.25, "g050":-.5, "g075":-.75, "g100":-1., "g200":-2., "g400":-4.}


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def select(cal):
    assert len(cal) == len(GATES) and {r["name"] for r in cal} == GATES.keys()
    scores = {}
    for r in cal:
        k = r["name"]
        assert float(r["gate"]) == GATES[k]
        a, b = float(r["seconds_a"]), float(r["seconds_b"])
        assert 0 < a < math.inf and 0 < b < math.inf
        scores[k] = math.sqrt(a*b)
        assert math.isclose(scores[k], float(r["score"]), rel_tol=1.e-10)
    return min(scores, key=lambda k:(scores[k], k!="g050"))


def bootstrap(tasks, draws=10000):
    """Each row is a new collection of prompt indices shared by all methods and cards."""
    rng = np.random.default_rng(20261224)
    return np.hstack([rng.choice(ii, (draws,len(ii))) for ds in TASKS
                      if len(ii := np.flatnonzero(tasks == ds))])


def analyze(rows, choice, draws=10000):
    methods = list(dict.fromkeys(["exact",choice,"g050","logged","one"]))
    ids = sorted(set(r["key"] for r in rows))
    n = sum(TASKS.values())
    assert len(ids) == n and len(rows) == n*len(methods)*2
    data = {(r["key"],r["card"],r["method"]):r for r in rows}
    assert len(data) == len(rows)
    tasks = np.array([data[i,"a","exact"]["dataset"] for i in ids])
    assert Counter(tasks) == TASKS
    arrays = {}
    for m in methods:
        for j in "ab":
            rs = [data[i,j,m] for i in ids]
            assert [r["dataset"] for r in rs] == tasks.tolist()
            vals = np.array([[float(r[k]) for k in ("seconds","tokens","checks","passed","bf16_match")] for r in rs])
            assert np.isfinite(vals).all() and (vals[:,0:2] > 0).all() and (vals[:,2] >= 0).all()
            assert np.all((vals[:,3] == -1) == (tasks == "chat"))
            assert np.isin(vals[:,3], [-1,0,1]).all() and np.isin(vals[:,4], [0,1]).all()
            arrays[m,j] = vals
        arrays[m,"pooled"] = (arrays[m,"a"]+arrays[m,"b"])/2
    for j in "ab":
        assert np.array_equal(arrays["g050",j][:,1:], arrays["logged",j][:,1:])
    comparisons = list(dict.fromkeys([("exact",choice),("exact","g050"),("exact","one"),
                                       ("exact","logged"),("g050","logged"),(choice,"one")]))
    if choice != "g050":
        comparisons.append((choice,"g050"))
    summ, pairs = [], []
    for ds in ["all", "graded", *TASKS]:
        if ds == "graded":
            include = tasks != "chat"
        else:
            include = tasks == ds if ds != "all" else np.ones(n, dtype=bool)
        inds = bootstrap(tasks[include], draws)
        for card in ("pooled","a","b"):
            totals, resampled = {}, {}
            for m in methods:
                x = arrays[m,card][include]
                t, tok, chk, _, same = x.sum(axis=0)
                assert chk > 0
                graded = x[:,3] >= 0
                correct = x[graded,3].sum()
                totals[m] = t
                resampled[m] = x[:,0][inds].sum(axis=1)
                summ.append(dict(dataset=ds,card=card,method=m,n=len(x),seconds=t,tokens=tok,
                                 tps=tok/t,checks=chk,committed_per_check=(tok-len(x))/chk,
                                 passed=correct if graded.any() else "",graded=graded.sum(),bf16_match=same))
            for left,right in comparisons:
                lo,hi = np.quantile(resampled[right]/resampled[left], [.025,.975])
                a,b = arrays[left,card][include],arrays[right,card][include]
                valid = a[:,3] >= 0
                diff = a[:,3]-b[:,3]
                q = (b[:,0]/b[:,1]).mean() / (a[:,0]/a[:,1]).mean()
                pairs.append(dict(dataset=ds,card=card,method=left,baseline=right,
                                equal_prompt_time_per_token_ratio=q,
                                left_only_passes=(diff[valid]>0).sum() if valid.any() else "",
                                right_only_passes=(diff[valid]<0).sum() if valid.any() else "",
                                speedup=totals[right]/totals[left],lower=lo,upper=hi,
                                tps_ratio=(a[:,1].sum()/totals[left])/(b[:,1].sum()/totals[right]),
                                graded=valid.sum(),pass_diff=diff[valid].sum() if valid.any() else "",
                                prompts_faster=(a[:,0] < b[:,0]).sum()))
    return summ,pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory",type=Path)
    path = ap.parse_args().directory
    with (path/"calibration.csv").open() as f:
        pick = select(list(csv.DictReader(f)))
    with (path/"requests.csv").open() as f:
        summ,pairs = analyze(list(csv.DictReader(f)),pick)
    write(path/"timing.csv",summ)
    write(path/"paired.csv",pairs)
    print("Chosen",pick)
    for r in pairs:
        if r["dataset"] == "all" and r["card"] == "pooled":
            print(r["method"],r["baseline"],*(round(r[k],4) for k in ("speedup","lower","upper")))


if __name__ == "__main__":
    main()
