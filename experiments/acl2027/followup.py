"""Join individually audited complete GPU blocks, with no cross-GPU timing ratios."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from .request_analysis import (block, obj, summarize, write_csv, DRAWS, est_mix)
from .panels import digest, read, STD
from .validate import validate
from .challenge_suite import CONFIG
from .inner_suite import CONFIG as NESTED
from .request_suite import SPECS
from .certificate import summary as certificate

EXPECTED = {"qwen":{"direct0","direct1","d4","db","s1","sb","replica"},
            "llama":{"direct0","direct1","d4","db","s1","sb","replica","bf16","s0"}}
REPLAY = {"shared","native","directkl","d4kl"}
SENS = {"sb05","sb5","d4b"}


def grades(path,file,rows):
    g=obj(path)
    assert g["source"]==digest(file) and g["manifest"]==STD
    d={v["prompt_id"]:float(v["pass"]) for v in g["samples"]}
    assert len(d)==len(g["samples"])==384 and set(d)=={x["prompt_id"] for x in rows if x["dataset"]!="chat"}
    assert set(d.values())<={0.,1.}
    return d


def add_additional(d,paths,meta,group,*,partial=False):
    model=meta["model"]
    seed=meta["seed"]
    root=Path(meta[group])
    original=Path(meta["timed"])
    v1=obj(original.parent/"preflight.json")
    pf=obj(root.parent/"preflight.json")
    for k in ("gpu","model","weights","sglang","inputs","packages"):
        assert v1[k]==pf[k],k
    if not partial:
        q=obj(root/"validated.json")
        assert q["complete"] and q["code"]==pf["code"] and q["gpu"]==pf["gpu"]
        assert {r["name"] for r in q["results"]}=={f.parent.name for f in root.glob('*/complete.json')}
    if group=="sensitivity":
        assert v1["code"]==pf["code"] and root.name==f'b{seed}'
    elif group=="nested":
        assert v1["code"]!=pf["code"] and root.name==f'i{seed}'
        if not partial:assert {r["name"] for r in q["results"]}==set(NESTED)
        coin={}
    else:
        assert v1["code"]!=pf["code"] and root.name==f'x{seed}'
    for file in sorted(root.glob('*/complete.json')):
        source=file.parent
        name=source.name
        if group=="sensitivity":
            assert name in SENS
            spec=SPECS[name]
        elif group=="nested":
            spec=NESTED[name]
        else:
            spec=CONFIG[name]
        cfg=obj(source/"configuration.json")
        a=cfg["args"]
        assert cfg["gpu"]==pf["gpu"] and cfg["git"]==pf["code"] and cfg["inputs"]==pf["inputs"]
        assert a["temp"]==1 and a["seed"]==seed and not a["teacher"] and not a["screen"]
        assert a["model"]==("qwen3_8b" if model=="qwen" else "llama31_8b")
        assert a["arm"]==spec[0] and a["panel"]=="standard"
        for flag in ("stock","short_buffer","shortcut","adaptive","full_draft","draft4","route"):
            assert bool(a.get(flag))==("--"+flag.replace("_","-") in spec)
        for option in ("budget","prefix_bound"):
            flag="--"+option.replace("_","-")
            assert a.get(option)==(float(spec[spec.index(flag)+1]) if flag in spec else None)
        assert not a.get("score_replay")
        v=validate(source,root/"logs"/(name+".txt"))
        if not partial:assert dict(name=name,**v) in q["results"]
        records=read(source/"records.jsonl")
        assert len(records)==464
        result=list(Path(meta[group+"_grade"]).glob("*-"+name+".json"))
        assert len(result)==1 or (partial and not result)
        sc=grades(result[0],source/"records.jsonl",records) if result else {}
        for row in records:
            pid=row["prompt_id"]
            reference=d[pid,"s1"]
            assert row["dataset"]==reference["task"] and row["prompt_tokens"]==reference["prompt_tokens"]
            assert row["prompt_tokens"]+row["cap"]==1024
            record=d.setdefault((pid,name),dict(prompt_id=pid,task=row["dataset"],method=name,model=model,seed=seed))
            assert "seconds" not in record
            record.update(seconds=row["seconds"],tokens=row["n"],checks=row["checks"],
                          prompt_tokens=row["prompt_tokens"],cap=float(row["cap_hit"]))
            if name in ("fd0","s0","point0","inner0"):
                record["kl"]=0.
            if name.startswith("route"):
                assert coin.setdefault(pid,row["exact_route"])==row["exact_route"]
                record["exact_route"]=float(row["exact_route"])
            if name in ("point1","inner1","routeS","routeD"):
                # Same *ideal* conditional laws as the corresponding replay.
                # At FD stochastic boundaries the posterior is hidden and
                # routeF is intentionally left without a KL estimate.
                key={"routeS":"mixS","routeD":"mixD"}.get(name,"s1")
                replay=d.get((pid,key),{})
                record.update({k:replay[k] for k in ("kl","ref_n") if k in replay})
            # In the ideal laws, changing only the buffer/check schedule
            # preserves the marginal output law of the causal KL controller.
            if name in ("s64","s32","adapt","dbfast"):
                replay=d[pid,"db" if name=="dbfast" else "sb"]
                record.update({k:replay[k] for k in ("kl","ref_n") if k in replay})
            if pid in sc:record["accuracy"]=sc[pid]
        paths.append(dict(model=model,seed=seed,arm=name,gpu_sha=hashlib.sha256(v["gpu"].encode()).hexdigest()[:10],
                          source=v["sha"],code=v["code"],requests=v["records"],tokens=v["tokens"],
                          memory_mib=v["memory_mib"],role="timed",grade_sha=digest(result[0]) if result else ""))


def score_path(lr,cost,mixture):
    """Independent prefix replay on a trajectory sampled from P, including its first draw."""
    assert 1<=len(lr)==len(cost)==len(mixture)
    # The prefill mixture is computed as (1-w)*p + w*p in FP64.
    # Arithmetic can leave a signed KL residual at machine precision.
    assert lr[0]==cost[0]==0. and abs(mixture[0])<=1.e-13
    assert all(abs(v)<=1+1.e-8 for v in lr)
    assert all(-1.e-9<=v<=.463 for v in cost)
    assert all(-1.e-9<=v<=k+1.e-8 for k,v in zip(cost,mixture,strict=True))
    total=0.
    peak=0.
    switched=False
    used=0
    for v in lr:
        if switched:break
        used+=1
        total+=v
        peak=max(peak,abs(total))
        switched=abs(total)>=1.-2.e-6
    assert peak<=2.
    # The expectation of the path-conditional cost, not its largest realization,
    # is controlled by the two-sided bound and by the randomized routing floor.
    guard=dict(kl=max(0.,math.fsum(cost[:used])),ref_n=len(cost),sample_kl=-total,
               max_log_ratio=peak,switch=float(switched),share_open=used/len(cost))
    route=dict(kl=max(0.,math.fsum(mixture[1:])),ref_n=len(cost),
               sample_kl=est_mix(math.fsum(lr),math.exp(-2)))
    return guard,route


def add_log_paths(d,paths,meta,*,partial=False):
    root=Path(meta["pathkl"])
    orig=Path(meta["timed"])
    model,seed=meta["model"],meta["seed"]
    assert root.name=="pathkl"+str(seed)
    pf,v1=obj(root.parent/"preflight.json"),obj(orig.parent/"preflight.json")
    assert pf["code"]!=v1["code"]
    for k in ("gpu","model","weights","sglang","inputs","packages"):
        assert pf[k]==v1[k]
    if meta.get("challenge"):
        assert Path(meta["challenge"]).parent==root.parent
    if not partial:
        report=obj(root/"validated.json")
        assert report["complete"] and report["gpu"]==pf["gpu"] and report["code"]==pf["code"]
        assert {q["name"] for q in report["results"]}=={"slog","dlog"}
        assert {f.parent.name for f in root.glob("*/complete.json")}=={"slog","dlog"}
    ref=Path(meta["reference"])
    target={r["prompt_id"]:r for r in read(ref)}
    assert len(target)==464
    for tag,uncapped,exact,guard,route in [("slog","s1","s0","sg","mixS"),("dlog","direct1","direct0","dg","mixD")]:
        folder=root/tag
        if not (folder/"complete.json").is_file():
            assert partial
            continue
        cfg=obj(folder/"configuration.json")
        a=cfg["args"]
        assert cfg["gpu"]==pf["gpu"] and cfg["git"]==pf["code"] and cfg["inputs"]==pf["inputs"]
        assert cfg["teacher_sha256"]==digest(ref) and a["temp"]==0 and a["teacher"] and a["kl"] and a["score_replay"]
        assert a["arm"]==CONFIG[tag][0] and a["seed"]==seed and a["panel"]=="standard"
        assert a["model"]==("qwen3_8b" if model=="qwen" else "llama31_8b")
        assert not any(a.get(k) for k in ("full_draft","stock","native","budget","prefix_bound","draft4","adaptive","short_buffer"))
        v=validate(folder,root/"logs"/(tag+".txt"))
        if not partial:assert dict(name=tag,**v) in report["results"]
        rows=read(folder/"records.jsonl")
        assert len(rows)==len(target) and {r["prompt_id"] for r in rows}==target.keys()
        signals=defaultdict(list)
        for t in read(folder/"diagnostics.jsonl"):signals[t["rid"]].append(t)
        for r in rows:
            pid=r["prompt_id"]
            raw=d[pid,uncapped]
            assert r["token_ids"]==target[pid]["token_ids"] and r["dataset"]==raw["task"]
            z=[0.]*int(tag=="dlog")
            lr,k,m=z.copy(),z.copy(),z.copy()
            for t in signals[r["rid"]]:
                assert len(lr)==t["start"] and t["n"]==len(t["mix_cost"])
                lr.extend(t["step_lr"])
                k.extend(t["step_cost"])
                m.extend(t["mix_cost"])
            assert len(k)==r["n"]
            assert math.isclose(math.fsum(k),raw["kl"],rel_tol=1.e-6,abs_tol=1.e-6), (tag,pid,sum(k),raw["kl"])
            g,q=score_path(lr,k,m)
            def new(method):
                return dict(model=model,seed=seed,prompt_id=pid,task=r["dataset"],method=method)
            d.setdefault((pid,guard),new(guard)).update(g)
            assert (pid,route) not in d
            old=d.get((pid,exact),{})
            if not partial:assert old
            w=math.exp(-2)
            for key in ("seconds","tokens","accuracy","cap"):
                if key in old and key in raw:q[key]=w*old[key]+(1-w)*raw[key]
            d[pid,route]=dict(**new(route),**q)
        paths.append(dict(model=model,seed=seed,arm=tag,gpu_sha=hashlib.sha256(v["gpu"].encode()).hexdigest()[:10],
                          source=v["sha"],code=v["code"],requests=v["records"],tokens=v["tokens"],
                          memory_mib=v["memory_mib"],role="path replay",grade_sha=""))


def marginal_paths(folder,reference):
    stats=defaultdict(list)
    for v in read(folder/"diagnostics.jsonl"):
        stats[v["rid"]].append(v)
    for r in read(folder/"records.jsonl"):
        rid,pid=r["rid"],r["prompt_id"]
        assert reference[pid]["token_ids"]==r["token_ids"]
        traces=stats[rid]
        assert len(traces)==r["n"]-1==r["checks"]
        assert all(x["start"]==j and x["n"]==1 for j,x in enumerate(traces,1))
        def total(key):
            return math.fsum(x[key] for x in traces)
        def kl(k):
            return max(0.,math.fsum(x["sums"][k][0] for x in traces))
        k=kl("full")
        assert k<=total("conditional_bound")+1.e-7
        yield pid,dict(kl=k,ref_n=r["n"],upper_kl=total("conditional_bound"),
                       sample_kl=total("realized"),ambiguous=sum(x["posterior_max"]<.99 for x in traces)),dict(
                           kl=kl("point"),ref_n=r["n"],sample_kl=total("realized_point"))


def add_marginal(d,paths,meta):
    root=Path(meta["marginal"])
    model,seed=meta["model"],meta["seed"]
    assert root.name=="m"+str(seed)
    pf,v1=obj(root.parent/"preflight.json"),obj(Path(meta["timed"]).parent/"preflight.json")
    for k in ("gpu","model","weights","sglang","inputs","packages"):assert pf[k]==v1[k]
    report=obj(root/"validated.json")
    assert report["complete"] and report["gpu"]==pf["gpu"] and report["code"]==pf["code"]
    ref=Path(meta["reference"])
    target={r["prompt_id"]:r for r in read(ref)}
    folder=root/"marginal"
    cfg=obj(folder/"configuration.json")
    a=cfg["args"]
    assert cfg["gpu"]==pf["gpu"] and cfg["git"]==pf["code"] and cfg["inputs"]==pf["inputs"]
    assert cfg["teacher_sha256"]==digest(ref) and a["temp"]==0 and a["teacher"] and a["kl"] and a["marginal"]
    assert a["arm"]=="direct_d1" and not a["draft4"] and a["seed"]==seed and a["panel"]=="standard"
    assert a["model"]==("qwen3_8b" if model=="qwen" else "llama31_8b")
    v=validate(folder,root/"logs/marginal.txt")
    assert [dict(name="marginal",**v)]==report["results"] and v["records"]==len(target)==464
    for pid,metrics,point in marginal_paths(folder,target):
        r=d[pid,"fd1"]
        assert "kl" not in r and "seconds" in r
        r.update(metrics)
        d[pid,"fdpoint"]=dict(model=model,seed=seed,prompt_id=pid,task=r["task"],method="fdpoint",**point)
    paths.append(dict(model=model,seed=seed,arm="marginal",gpu_sha=hashlib.sha256(v["gpu"].encode()).hexdigest()[:10],
                      source=v["sha"],code=v["code"],requests=v["records"],tokens=v["tokens"],
                      memory_mib=v["memory_mib"],role="marginal replay",grade_sha=""))


def collect(meta,partial=False):
    m,b=meta["model"],meta["seed"]
    timed=Path(meta["timed"])
    diag=Path(meta["diagnostic"])
    ref=Path(meta["reference"]) if meta.get("reference") else None
    if not partial:
        for folder,names in [(timed,EXPECTED[m]),(diag,REPLAY)]:
            report=obj(folder/"validated.json")
            assert report["complete"] and report["args"]["seed"]==b
            assert {r["name"] for r in report["results"]}==names
            assert {f.parent.name for f in folder.glob("*/complete.json")}==names
    data,paths=block(m,b,timed,diag,Path(meta["grade"]),ref,partial=partial)
    pf=obj(timed.parent/"preflight.json")
    assert all(row["code"]==pf["code"] and row["tokens"]>0 for row in paths)
    if not partial:assert len(paths)==len(EXPECTED[m])+len(REPLAY)
    d={(r["prompt_id"],r["method"]):r for r in data}
    assert len(data)==len(d)
    if m=="qwen":
        g=Path(meta["reference_grade"])
        rows=read(ref)
        scores=grades(g,ref,rows)
        for x in rows:
            assert x["temperature"]==1 and x["seed"]==b and x["arm"]=="bf16"
            pid=x["prompt_id"]
            assert (pid,"bf16") not in d
            # Reused reference samples are separate hardware. Do not transfer time.
            d[pid,"bf16"]=dict(model=m,seed=b,prompt_id=pid,method="bf16",task=x["dataset"],
                               tokens=x["n"],cap=float(x["cap_hit"]),prompt_tokens=x["prompt_tokens"],kl=0.)
            if pid in scores:d[pid,"bf16"]["accuracy"]=scores[pid]
        paths.append(dict(model=m,seed=b,arm="bf16",gpu_sha="",source=digest(ref),
                          code="",requests=len(rows),tokens=sum(x['n'] for x in rows),memory_mib="",
                          role="previous reference only",grade_sha=digest(g)))
    for group in ("sensitivity","challenge"):
        if meta.get(group):
            add_additional(d,paths,meta,group,partial=partial)
    if meta.get("pathkl"):
        add_log_paths(d,paths,meta,partial=partial)
    if meta.get("marginal"):
        add_marginal(d,paths,meta)
    if meta.get("nested"):
        add_additional(d,paths,meta,"nested",partial=partial)
    assert len({r["gpu_sha"] for r in paths if r["role"]!="previous reference only"})==1
    if not partial:
        # Make omissions fail even if every method drops the same task.
        for name in {a for _,a in d}:
            v=[r for (_,a),r in d.items() if a==name]
            assert Counter(x["task"] for x in v)==dict(gsm8k=128,humaneval=128,mbpp=128,chat=80)
            if any("seconds" in x for x in v):
                assert len([x for x in v if "seconds" in x])==464
                assert sum("accuracy" in x for x in v)==384
        assert all("kl" in d[pid,a] for pid,a in d if a in ("sb","s1","d4","direct1","db","replica"))
    return [d[k] for k in sorted(d)],paths


def read_csv(path):
    return [{k:v if k in ("model","method","task","prompt_id") else int(v) if k=="seed" else float(v)
             for k,v in r.items() if v!=""} for r in csv.DictReader(path.open())]


def describe(data):
    # Descriptive request quantiles, never interpreted as simultaneous serving.
    groups=defaultdict(list)
    for x in data:
        if x["method"].startswith("mix") or "seconds" not in x:continue
        for t in (x["task"],"all"):
            groups[x["model"],x["method"],t].append(x)
    for (m,k,t),r in sorted(groups.items()):
        secs=[x["seconds"] for x in r]
        n=[x["tokens"] for x in r]
        yield dict(model=m,method=k,task=t,samples=len(r),seconds=sum(secs),total_tokens=sum(n),
                   pass_count=sum(x["accuracy"] for x in r if "accuracy" in x),
                   graded=sum("accuracy" in x for x in r),capped=int(sum(x["cap"] for x in r)),
                   time_p50=np.median(secs),time_p95=np.quantile(secs,.95),
                   length_p50=np.median(n),length_p95=np.quantile(n,.95))


def prepare(data,output,draws=DRAWS):
    # Every row in a comparison belongs to a single model and repeated seeds
    # are kept on the same side of each prompt bootstrap.
    output.mkdir(exist_ok=True,parents=True)
    summarize(output,data,draws)
    write_csv(output/"certificate.csv",certificate(data))
    write_csv(output/"requests_summary.csv",describe(data))


def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--manifest",type=Path)
    g.add_argument("--csv",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--partial",action="store_true")
    p.add_argument("--draws",type=int,default=DRAWS)
    a=p.parse_args()
    if a.csv:
        data=read_csv(a.csv)
    else:
        payload=obj(a.manifest)
        assert len({(r["model"],r["seed"]) for r in payload})==len(payload)
        data,audit=[],[]
        for m in payload:
            r,q=collect(m,partial=a.partial)
            data.extend(r)
            audit.extend(q)
        write_csv(a.out/"per_prompt.csv",data)
        write_csv(a.out/"audit.csv",audit)
    prepare(data,a.out,a.draws)


if __name__=="__main__":
    main()
