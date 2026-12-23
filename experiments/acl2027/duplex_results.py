"""Separate target and decoder histories for a two-sided KL comparison."""
from collections import defaultdict
from pathlib import Path
import argparse
import math
import numpy as np
from .duplex_suite import TAGS
from .panels import read, digest
from .request_analysis import obj,write_csv,replay_rows,est_mix,TASKS,SEED
from .validate import validate


def reduce_rows(folder,source,tag,small=False):
    cfg=obj(folder/"configuration.json")
    args=cfg["args"]
    assert cfg["teacher_sha256"]==digest(source)
    arm,method,native=TAGS[tag]
    assert args["arm"]==arm and args["native"]==native and args["duplex"] and args["teacher"]
    ref={r["prompt_id"]:r for r in read(source)}
    traces=defaultdict(list)
    for x in read(folder/"diagnostics.jsonl"):
        traces[x["rid"]].append(x)
    result={}
    for r in read(folder/"records.jsonl"):
        pid=r["prompt_id"]
        t=ref[pid]
        assert t["token_ids"]==r["token_ids"] and t["prompt_tokens"]==r["prompt_tokens"]
        if not small:
            assert t["temperature"]==1 and t["seed"]==args["seed"]
            assert t["arm"]==dict(bf16="bf16",replica="replica_dflash",s1="hier_d1",direct1="direct_d1")[method]
        group=traces[r["rid"]]
        omit=int(tag=="dd")
        n=t["n"]
        pos=omit
        for x in group:
            assert x["start"]==pos
            pos+=x["n"]
        assert pos==n
        def sums(k):
            return np.sum([v["duplex"][k] for v in group],axis=0) if group else np.zeros(7)
        law=sums("law")
        if group:assert abs(law[6]-group[-1]["evidence"])<1.e-6
        if native:
            mix=sums("mix20")
            assert abs(mix[6]+est_mix(law[6],.2))<1.e-6
        else:
            assert max(law[3:6])<1.e-6
        entropy=[h for x in group for h in x["p_entropy"]]
        assert len(entropy)==n-omit
        tail=sum(entropy[-64:])/64 if n>=65 else None
        approx_surprise=sum(x["surprisal"] for x in group)
        excess=(approx_surprise-sum(entropy) if tag=="rp" else
                approx_surprise-law[6]-sum(x["q_entropy"] for x in group))
        assert pid not in result
        result[pid]=dict(law=law,mix=mix if native else None,n=n,task=r["dataset"],cap=int(t["cap_hit"]),
                         tail=tail,scored=n-omit,nll_residual=excess)
    return result


def collect(meta):
    root=Path(meta["root"])
    timed=Path(meta["timed"])
    diag=Path(meta["diagnostic"])
    ref=Path(meta["reference"])
    m=meta["model"]
    seed=int(meta["seed"])
    v1=obj(timed.parent/"preflight.json")
    pf=obj(root.parent/"preflight.json")
    for k in ("gpu","model","weights","sglang","inputs","packages"):assert pf[k]==v1[k]
    report=obj(root/"validated.json")
    assert report["complete"] and report["gpu"]==pf["gpu"] and report["code"]==pf["code"]
    assert {r["name"] for r in report["results"]}==set(TAGS)
    target={r["prompt_id"]:r for r in read(ref)}
    data={}
    for tag,(arm,method,native) in TAGS.items():
        folder=root/tag
        cfg=obj(folder/"configuration.json")
        assert cfg["args"]["seed"]==seed and cfg["args"]["panel"]=="standard"
        assert cfg["gpu"]==pf["gpu"] and cfg["git"]==pf["code"] and cfg["inputs"]==pf["inputs"]
        v=validate(folder,root/"logs"/(tag+".txt"))
        assert dict(name=tag,**v) in report["results"]
        src=ref if tag=="rp" else timed/method/"records.jsonl"
        data[tag]=reduce_rows(folder,src,tag)
        assert len(data[tag])==464 and data[tag].keys()==target.keys()
    f={tag:dict(replay_rows(diag/tag,tag,target)) for tag in ("shared","directkl","native")}
    for pid,t in target.items():
        p,r,s,d=[data[j][pid] for j in ("rp","rr","ss","dd")]
        assert max(abs(p["law"][0]-f["native"][pid]["replica"]["kl"]),
                   abs(p["law"][6]-f["native"][pid]["replica"]["llr"]))<1.e-5
        u=.2*p["mix"]+.8*r["mix"]
        task=t["dataset"]
        common=dict(model=m,task=task,seed=seed,prompt_id=pid,ref_n=t["n"])
        yield dict(**common,method="mix20",forward=p["mix"][0],reverse=u[1],output_n=.2*p["n"]+.8*r["n"],
                   signed_forward=-p["mix"][6],signed_reverse=u[6],outside_p=p["mix"][3],outside_q=u[4],
                   stop_l1_p=p["mix"][5],stop_l1_q=u[5],route_information=.8*r["law"][1]-u[1])
        for method,rec,fwd in (("replica",r,p["law"][0]),("direct1",d,f["directkl"][pid]["direct1"]["kl"]),
                              ("s1",s,f["shared"][pid]["s1"]["kl"]),("bf16",p,0.)):
            raw=method=="replica"
            base=method=="bf16"
            tvals={} if rec["tail"] is None else dict(tail_entropy=rec["tail"],high_tail=float(rec["tail"]>6))
            v=dict(**common,method=method,forward=fwd,reverse=0. if base else rec["law"][1],
                output_n=rec["n"],signed_reverse=0. if base else rec["law"][6],outside_p=p["law"][3] if raw else 0.,
                outside_q=rec["law"][4] if raw else 0.,stop_l1_p=p["law"][5] if raw else 0.,
                stop_l1_q=rec["law"][5] if raw else 0.,scored=rec["scored"],nll_residual=rec["nll_residual"],
                capped=rec["cap"],**tvals)
            if raw:v.update(signed_forward=-p["law"][6])
            yield v


def summary(data,draws=10000):
    result=[]
    for model in sorted({r["model"] for r in data}):
        for task in ("all","graded",*TASKS):
            include=[r for r in data if r["model"]==model and
                     (task=="all" or r["task"]==task or (task=="graded" and r["task"]!="chat"))]
            seeds=sorted(set(r["seed"] for r in include))
            labels={r["prompt_id"]:r["task"] for r in include}
            ids=sorted(labels)
            assert len(ids)==dict(all=464,graded=384,chat=80).get(task,128)
            n=len(ids)
            weights=np.zeros((draws+1,n))
            weights[0]=1/n
            rng=np.random.default_rng(SEED)
            for l in sorted(set(labels.values())):
                ix=[i for i,pid in enumerate(ids) if labels[pid]==l]
                weights[1:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=draws)/n
            changes={}
            def emit(method,key,v):
                lo,hi=np.quantile(v[1:],[.025,.975])
                result.append(dict(model=model,seed_set="/".join(map(str,seeds)),task=task,prompts=n,
                                   method=method,metric=key,value=v[0],lo=lo,hi=hi))
            for method in ("s1","direct1","replica","mix20","bf16"):
                records={(r["seed"],r["prompt_id"]):r for r in include if r["method"]==method}
                assert len(records)==n*len(seeds)
                keys=set.intersection(*(set(r.keys()) for r in records.values()))-{
                    "task","method","model","seed","prompt_id","tail_entropy","high_tail"}
                def calc(key):
                    return weights@np.asarray([[records[s,i][key] for i in ids] for s in seeds]).mean(0)
                vals={key:calc(key) for key in sorted(keys)}
                for a,b in (("outside_p","ref_n"),("outside_q","output_n"),("stop_l1_p","ref_n"),
                            ("stop_l1_q","output_n"),("nll_residual","scored")):
                    if a in vals:vals[a+"_per_token"]=vals[a]/vals[b]
                for k,v in vals.items():emit(method,k,v)
                changes[method]=vals
            for other in ("direct1","replica","mix20"):
                for k in ("forward","reverse"):
                    emit("s1-"+other,k,changes["s1"][k]-changes[other][k])
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data=[r for meta in obj(a.manifest) for r in collect(meta)]
    write_csv(a.out/"per_prompt.csv",data)
    write_csv(a.out/"paired.csv",summary(data))


if __name__=="__main__":main()
