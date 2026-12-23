"""Bounds for expected forward KL under causal spending.

A path cost sums KLs at reference prefixes. It is never a realized
log-likelihood ratio. The sandwich applies to expectations under the
reference law. Its sample counterparts are paired path averages.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import math


def bracket(base, budget, delta=1., tokens=0, pad=0.):
    if any(not math.isfinite(float(t)) or t<0 for t in (base,budget,delta,tokens,pad)):
        raise ValueError("require finite nonnegative costs and budgets")
    upper=min(base, budget)
    # A positive rounding fee epsilon on each changed row may push a
    # trajectory across B even when its unpadded cost lies slightly below B.
    err=(delta**2/8+pad*tokens) if base+pad*tokens>budget else 0.
    return max(0.,upper-err),upper


def summary(rows,*,pad=2.e-6):
    # One source file may contain multiple models. Keep seeds clustered by
    # prompt for inference elsewhere. This is an arithmetic audit only.
    slots=defaultdict(dict)
    for r in rows:
        k=(r["model"],str(r["seed"]),r["prompt_id"],r["task"])
        if r["method"] in slots[k]:
            raise ValueError("duplicate path")
        slots[k][r["method"]]=r
    results=defaultdict(list)
    for (model,seed,prompt,ds),arms in slots.items():
        for a,b,B in (("s1","sb05",.5),("s1","sb",2.),("s1","sb5",5.),
                      ("direct1","db",2.),("d4","d4b",2.)):
            if a not in arms or b not in arms or not arms[b].get("ref_n"):
                continue
            k,K=float(arms[a]["kl"]),float(arms[b]["kl"])
            n=int(float(arms[a]["ref_n"]))
            assert n==int(float(arms[b]["ref_n"])) and n>=1
            # Position 1 is the BF16 prefill sample. No fee is needed there.
            low,high=bracket(k,B,tokens=n-1,pad=pad)
            if not low-2e-7 <= K <= high+2e-7:
                raise ValueError(f"invalid KL bracket {k=} {K=} {B=} {low=} {high=}")
            for task in ("all",ds)+(() if ds in ("chat","alpaca") else ("graded",)):
                for group in ("all",seed):
                    results[model,task,group,a,b,B].append(
                        (k,K,low,high,k>B,n,k+(n-1)*pad>B,high-K))
    for (model,task,seed,a,b,B),data in sorted(results.items()):
        base,kl,lo,hi,cross,N,possible,slack=map(list,zip(*data,strict=True))
        def avg(x):
            return math.fsum(x)/len(x)
        yield dict(model=model,task=task,seed=seed,unrestricted=a,bounded=b,budget=B,
                   samples=len(data),mean_uncapped=avg(base),low=avg(lo),measured=avg(kl),
                   high=avg(hi),mean_gap=avg(slack),worst_gap=max(slack),
                   above_budget=sum(cross),fraction_above=avg(cross),
                   fraction_tokens_on_paths_above=sum(n for n,c in zip(N,cross) if c)/sum(N),
                   possible_with_pad=sum(possible),max_measured=max(kl))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("data",type=Path)
    ap.add_argument("output",type=Path)
    a=ap.parse_args()
    with a.data.open() as f:
        rows=list(summary(csv.DictReader(f)))
    if not rows:
        raise ValueError("no comparable trajectories")
    with a.output.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
