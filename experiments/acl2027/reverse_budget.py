"""Audit the two directions of the KL budget on saved histories.

The chain-rule reverse estimate requires trajectories drawn from the *same*
budgeted arm.  Rows on P histories check the pathwise inequalities only.
The old replay computes both conditional KL directions in double precision.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def constant(delta):
    """Sason and Verdu's relative entropy ratio, at exp(delta)."""
    if delta < 0 or not math.isfinite(delta):
        raise ValueError("finite nonnegative delta required")
    if delta < 1.e-5:
        # numerator and denominator in the exact ratio both vanish quadratically
        return 1. + delta/3. + delta*delta/18.
    return (delta + math.expm1(-delta)) / (1. - (1.+delta)*math.exp(-delta))


def binary(d, x):
    """Stable forward and reverse KL for p=(x,1-x), q=(e^d x,1-e^d x)."""
    y=math.exp(d)*x
    if d<=0 or not 0<x<y<1:
        raise ValueError("positive probabilities and slack required")
    t=math.log1p((y-x)/(1.-y))
    return -d*x+(1-x)*t, d*y-(1-y)*t


def extract(meta,arm,own):
    from .panels import digest,read,STD
    from .validate import validate
    m,sd=meta["model"],meta["seed"]
    tag,key={"sb":("shared","s"),"db":("directkl","d"),"d4b":("d4kl","d")}[arm]
    if own:
        assert arm in ("sb","db")
    folder=(Path(meta["own"][arm]) if own else Path(meta["diagnostic"]))/tag
    src=Path(meta["timed"])/arm/"records.jsonl" if own else Path(meta["reference"])
    def obj(f):
        return json.loads(f.read_text())
    pf=obj(Path(meta["timed"]).parent/"preflight.json")
    assert digest(src)==obj(src.parent/"complete.json")["records_sha256"]
    cfg=obj(folder/"configuration.json")
    assert cfg["gpu"]==pf["gpu"] and cfg["git"]==pf["code"]
    assert cfg["inputs"]==pf["inputs"] and cfg["inputs"]["standard"]==STD
    a=cfg["args"]
    assert cfg["teacher_sha256"]==digest(src) and a["kl"] and a["temp"]==0
    assert a["seed"]==sd and a["draft4"]==(arm=="d4b") and not a["native"]
    assert a["arm"]==("hier_d1" if arm=="sb" else "direct_d1")
    assert a["model"]=={"qwen":"qwen3_8b","llama":"llama31_8b"}[m]
    if own:
        source_args=obj(src.parent/"configuration.json")["args"]
        assert source_args["budget"]==2 and source_args["temp"]==1
        assert all(source_args[k]==a[k] for k in ("seed","panel","arm","model","draft4"))
        assert not source_args["teacher"]
    report=obj(folder.parent/"validated.json")
    v=validate(folder,folder.parent/"logs"/(tag+".txt"))
    assert report["complete"] and dict(name=tag,**v) in report["results"]
    refs={r["prompt_id"]:r for r in read(src)}
    cases=read(folder/"records.jsonl")
    assert len(cases)==len(refs)==464 and set(refs)=={r["prompt_id"] for r in cases}
    groups=defaultdict(list)
    for tr in read(folder/"diagnostics.jsonl"):
        groups[tr["rid"]].append(tr)
    for r in cases:
        pid=r["prompt_id"]
        y=refs[pid]
        assert y["token_ids"]==r["token_ids"] and y["seed"]==sd and y["temperature"]==1
        index=0 if key=="s" else 1
        fwd,rev=[],[]
        for tr in groups[r["rid"]]:
            assert index==tr["start"]
            index+=tr["n"]
            if tr.get("prefill"):
                assert key=="s" and index==1
                continue
            u,v,_=tr["sums"][key+"B2"]
            assert min(u,v)>=-1.e-8 and v<=constant(1)*u+1.e-8
            fwd.append(u)
            rev.append(v)
        assert index==y["n"]
        first,second=map(math.fsum,(fwd,rev))
        assert first<=2.+1.e-6 and second<=constant(1)*first+1.e-6
        yield dict(model=m,seed=sd,task=r["dataset"],prompt_id=pid,method=arm,
                   history="own" if own else "target",tokens=index,
                   conditional_forward=first,conditional_reverse=second)


def groups(data):
    grouped=defaultdict(list)
    for x in data:
        for task in ("all",x["task"]):
            grouped[x["model"],task,x["method"],x["history"]].append(x)
    for (m,t,k,h),rows in sorted(grouped.items()):
        seeds=sorted({int(r["seed"]) for r in rows})
        ids={(int(r["seed"]),r["prompt_id"]) for r in rows}
        expected=464 if t=="all" else 80 if t=="chat" else 128
        assert len(rows)==len(ids)==expected*len(seeds)
        direction="forward" if h=="target" else "reverse"
        values=[float(r["conditional_"+direction]) for r in rows]
        yield dict(model=m,task=t,method=k,history=h,seed_set="/".join(map(str,seeds)),
                   samples=len(rows),direction=direction,mean_kl=math.fsum(values)/len(values),
                   largest_path_cost=max(values),ceiling=2. if h=="target" else 2.*constant(1.))


def save(f,rows):
    rows=list(rows)
    with f.open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    data=[]
    for meta in json.loads(args.manifest.read_text()):
        for arm in ("sb","db","d4b"):
            data.extend(extract(meta,arm,False))
            if arm in meta.get("own",{}):
                data.extend(extract(meta,arm,True))
    save(args.out/"budget_paths.csv",data)
    save(args.out/"budget_kl.csv",groups(data))
