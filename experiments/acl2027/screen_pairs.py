"""Reconstruct greedy transcripts and pair raw and replica proposals at each prefix.

Retain counts per prompt, never the underlying generated programs. Separate exact
ties, near misses, stop violations, and misses above threshold. Tests use the
same BF16 prefix for both proposals, even when the raw choice would be rejected.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .panels import digest, read, STD

MODELS = {"meta-llama/Llama-3.1-8B-Instruct":"llama","Qwen/Qwen3-8B":"qwen"}
BINS = ("hit", "tie", "near", "far", "stop")
KEYS = ("n","fixed","induced","both_fail","both_pass","both_disagree",
        "both_disagree_fixed","both_disagree_induced","both_strict","strict_fixed",
        "strict_induced","strict_both_pass","strict_both_fail","changed","bonus",
        *(f"{label}_{name}" for label in ("raw","replica") for name in BINS))


def classify(i, best, gap, eos):
    assert math.isfinite(gap) and gap>=0
    if i==best:
        assert gap==0
        return "hit"
    if i in eos or best in eos:
        return "stop"
    if gap==0:return "tie"
    return "near" if gap<=1 else "far"


def pair(row, blocks, eos, delta):
    total={k:Counter({n:0 for n in KEYS}) for k in ("reached","submitted")}
    emitted=row["token_ids"][:1]
    assert len(emitted)==1 and len(row["token_ids"])==row["n"]
    for step in blocks:
        assert step["start"]==len(emitted)
        a=step["accepted"]
        tokens=step["replica"]
        assert 0<=a<=len(tokens) and len(tokens)>0
        for j,(x,y,b,gx,gy) in enumerate(zip(step["raw"],tokens,step["target"],
                        step["raw_gap"],step["replica_gap"],strict=True)):
            assert x>=-1 and y>=0 and b>=0
            reached=j<=a
            sy=classify(y,b,gy,eos)
            if reached:
                assert (sy=="hit" or (delta==1 and sy in ("tie","near")))==(j<a)
            labels=("reached","submitted") if reached else ("submitted",)
            if x==-1:
                for label in labels:total[label]["bonus"]+=1
                continue
            sx=classify(x,b,gx,eos)
            if x==y:assert gx==gy
            f=sx in ("stop","far")
            h=sy in ("stop","far")
            transition=("both_fail" if h else "fixed") if f else ("induced" if h else "both_pass")
            for label in labels:
                z=total[label]
                z["raw_"+sx]+=1
                z["replica_"+sy]+=1
                z["n"]+=1
                z[transition]+=1
                z["changed"]+=int(x!=y)
                if x!=b and y!=b:
                    z["both_disagree"]+=1
                    if transition in ("fixed","induced"):
                        z["both_disagree_"+transition]+=1
                if sx in ("near","far") and sy in ("near","far"):
                    z["both_strict"]+=1
                    z["strict_"+transition]+=1
        emitted.extend(tokens[:a]+step["target"][a:a+1])
    assert emitted==row["token_ids"]
    assert total["reached"]["n"]+total["reached"]["bonus"]==len(emitted)-1
    assert not any(t in eos for t in emitted[:-1])
    return total


def extract(path):
    cfg=json.loads((path/"configuration.json").read_text())
    info=json.loads((path/"complete.json").read_text())
    src=path/"records.jsonl"
    args=cfg["args"]
    assert info["records_sha256"]==digest(src) and info["n"]==464
    assert cfg["inputs"]["standard"]==STD and cfg["inputs"]["eos"]==cfg["eos"]
    model=MODELS[cfg["inputs"]["model"]]
    assert args["screen"] and args["temp"]==0 and args["panel"]=="standard"
    delta=int(cfg["env"]["TINYML_HIER_DELTA"])
    assert delta in (0,1) and args["arm"]=="hier_d"+str(delta)
    records=read(src)
    assert len({v["prompt_id"] for v in records})==len({v["rid"] for v in records})==464
    assert Counter(x["dataset"] for x in records)==dict(gsm8k=128,mbpp=128,humaneval=128,chat=80)
    traces=defaultdict(list)
    for x in read(path/"diagnostics.jsonl"):
        if x["rid"] not in ("warmup0","warmup1"):traces[x["rid"]].append(x)
    for r in records:
        assert r["temperature"]==0 and r["arm"]==args["arm"] and r["seed"]==17
        counts=pair(r,traces.pop(r["rid"],[]),set(cfg["eos"]),delta)
        for use,z in counts.items():
            yield dict(model=model,slack=delta,selection=use,prompt_id=r["prompt_id"],
                       task=r["dataset"],**z)
    assert not traces


def summarize(data):
    groups=defaultdict(list)
    for r in data:
        for task in ("all",r["task"]):
            groups[r["model"],r["slack"],r["selection"],task].append(r)
    for (model,delta,use,task),grp in sorted(groups.items()):
        t={k:sum(int(x[k]) for x in grp) for k in KEYS}
        assert t["n"]==sum(t[k] for k in ("fixed","induced","both_pass","both_fail"))
        assert t["both_strict"]==sum(t["strict_"+k] for k in ("fixed","induced","both_pass","both_fail"))
        assert t["both_strict"]<=t["both_disagree"]<=t["n"]
        summary={}
        for meth in ("raw","replica"):
            assert t["n"]==sum(t[meth+"_"+k] for k in BINS)
            miss=t["n"]-t[meth+"_hit"]
            kept=t[meth+"_tie"]+t[meth+"_near"]
            assert miss-kept==t["both_fail"]+t["fixed" if meth=="raw" else "induced"]
            summary[meth+"_kept_pct"]=100*kept/miss if miss else ""
            non_stop=t[meth+"_near"]+t[meth+"_far"]
            summary[meth+"_near_strict_pct"]=100*t[meth+"_near"]/non_stop if non_stop else ""
        yield dict(model=model,slack=delta,selection=use,task=task,prompts=len(grp),**t,**summary)


def uncertainty(rows,draws=10000):
    """Bootstrap paired, prompt-clustered differences in pass rates, in points."""
    import numpy as np
    for model in sorted({r["model"] for r in rows}):
        for delta in (0,1):
            for use in ("reached","submitted"):
                data=sorted([r for r in rows if (r["model"],int(r["slack"]),r["selection"])==
                             (model,delta,use)],key=lambda r:r["prompt_id"])
                rng=np.random.default_rng(20261223)
                weights=np.zeros((draws+1,len(data)))
                weights[0]=1.
                for task in sorted({r["task"] for r in data}):
                    ids=[i for i,r in enumerate(data) if r["task"]==task]
                    n=len(ids)
                    weights[1:,ids]=rng.multinomial(n,np.full(n,1/n),size=draws)
                def total(key):
                    return weights @ np.array([int(r[key]) for r in data],dtype=float)
                groups=[
                    ("all_pairs",total("fixed")-total("induced"),total("n")),
                    ("both_miss",total("both_disagree_fixed")-total("both_disagree_induced"),total("both_disagree")),
                    ("strict",total("strict_fixed")-total("strict_induced"),total("both_strict"))]
                for subset,change,size in groups:
                    if size[0]==0:continue
                    est=100*change[0]/size[0]
                    lo,hi=np.quantile(100*change[1:]/size[1:],[.025,.975]) if size.min()>0 else ("","")
                    yield dict(model=model,slack=delta,selection=use,subset=subset,n=int(size[0]),
                               pass_gain_pp=est,lo=lo,hi=hi)


def write(out,name,data):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,required=True,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=[]
    audit=[]
    for run in a.runs:
        for f in sorted(run.glob("*/configuration.json")):
            if not json.loads(f.read_text())["args"]["screen"]:continue
            part=list(extract(f.parent))
            r=part[0]
            audit.append(dict(model=r["model"],slack=r["slack"],records=digest(f.parent/"records.jsonl"),
                              diagnostics=digest(f.parent/"diagnostics.jsonl"),configuration=digest(f)))
            rows.extend(part)
    assert rows and len({(r["model"],r["slack"],r["selection"],r["prompt_id"]) for r in rows})==len(rows)
    assert len({r["prompt_id"] for r in rows})==464
    assert all({x["slack"] for x in rows if x["model"]==m}=={0,1} for m in {x["model"] for x in rows})
    result=list(summarize(rows))
    a.out.mkdir(exist_ok=True,parents=True)
    write(a.out,"counts.csv",rows)
    write(a.out,"summary.csv",result)
    write(a.out,"traces.csv",audit)
    write(a.out,"intervals.csv",list(uncertainty(rows)))
    for r in result:
        if r["selection"]=="reached" and r["task"]=="all":
            print(*(r[k] for k in ("model","slack","n","fixed","induced","raw_kept_pct","replica_kept_pct",
                  "raw_near_strict_pct","replica_near_strict_pct","both_disagree","both_disagree_fixed","both_disagree_induced")))


if __name__=="__main__":
    main()
