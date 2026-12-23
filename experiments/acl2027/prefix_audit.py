"""Full-answer divergences by bounded importance weights on target histories.

The primary forward estimate sums conditional KLs.  The forward check and
reverse estimate subtract a mean-zero control variate. Values are empirical
estimates with prompt-cluster uncertainty, not deterministic guarantees.
"""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import numpy as np

from .request_analysis import SEED, DRAWS, write_csv


def contributions(logw, c=2.):
    """One draw from P with logw = log(G(y)/P(y))."""
    if not 0 < c < 100 or not abs(logw) <= c + 1.e-9:
        raise ValueError("Only bounded stopped paths are eligible")
    w, change = math.exp(logw), math.expm1(logw)
    return dict(weight=w, forward_check=change-logw,
                reverse=w*logw-change, total_variation=.5*abs(change))


def analyze(raw, draws=DRAWS):
    groups = defaultdict(dict)
    design = defaultdict(dict)
    for r in raw:
        m, method = r["model"],r["method"]
        if method not in ("sg","dg"):
            continue
        h = float(r["max_log_ratio"])
        logw = -float(r["sample_kl"])
        assert -1.e-9 <= h <= 2.+1.e-9 and abs(logw) <= h+1.e-9
        closed = float(r["switch"])
        assert closed == float(h>=1.-2.e-6) and 0<float(r["share_open"])<=1.
        obs = contributions(logw)
        obs.update(forward=float(r["kl"]), switched=closed)
        pid=r["prompt_id"]
        j=(int(r["seed"]),pid)
        assert design[m].setdefault(pid,r["task"])==r["task"]
        assert j not in groups[m, method]
        groups[m,method][j]=obs
    assert groups
    out=[]
    for m,labels in sorted(design.items()):
        a,b = groups[m,"sg"], groups[m,"dg"]
        assert a.keys()==b.keys() and a
        seeds=sorted({k[0] for k in a})
        ids=sorted(labels)
        assert len(a)==len(seeds)*len(ids)
        names=list(next(iter(a.values())))
        weights=np.zeros((draws+1,len(ids)))
        weights[0,:]=1./len(ids)
        rng=np.random.default_rng(SEED)
        for task in sorted(set(labels.values())):
            ix=[i for i,k in enumerate(ids) if labels[k]==task]
            weights[1:,ix]=rng.multinomial(len(ix),np.full(len(ix),1./len(ix)),size=draws)/len(ids)
        def dist(group):
            vals=np.array([[[group[s,i][k] for k in names] for s in seeds] for i in ids])
            return weights@vals.mean(axis=1)
        u,v=dist(a),dist(b)
        for name,sums in (("sg",u),("dg",v),("sg-dg",u-v)):
            for k,x in zip(names,sums.T,strict=True):
                lo,hi=np.quantile(x[1:],[.025,.975])
                out.append(dict(model=m,method=name,metric=k,prompts=len(ids),
                                seeds="/".join(map(str,seeds)),value=x[0],lo=lo,hi=hi))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    f=p.parse_args().folder
    with (f/"per_prompt.csv").open() as fp:
        data=analyze(csv.DictReader(fp))
    write_csv(f/"prefix_audit.csv",data)
    for r in data:
        if r["method"]=="sg-dg" and r["metric"]!="reverse":continue
        print(r["model"],r["method"],r["metric"],*(round(float(r[k]),4) for k in ("value","lo","hi")))


if __name__=="__main__":
    main()
