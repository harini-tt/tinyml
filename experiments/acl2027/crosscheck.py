"""Audit released point estimates independently with only the Python standard library.

Usage: python crosscheck.py PATH/TO/primary [PATH/TO/challenge43 ...]
No model, network, GPU, or program execution is needed.
"""
import csv
import math
from collections import Counter,defaultdict
from pathlib import Path
import sys


def rows(path):
    with path.open(newline="") as file:
        yield from csv.DictReader(file)


def eq(actual,expected,*location):
    assert math.isclose(float(actual),float(expected),abs_tol=2.e-8,rel_tol=1.e-8), (location,actual,expected)


def recompute(folder,*,partial=False):
    assert __debug__
    bykey=defaultdict(dict)
    versions=defaultdict(set)
    signatures={}
    for r in rows(folder/"per_prompt.csv"):
        model,name,pid,seed=r["model"],r["method"],r["prompt_id"],r["seed"]
        assert seed in ("17","43","109","2027")
        assert r["task"] in ("gsm8k","humaneval","mbpp","chat","alpaca")
        if r.get("prompt_tokens"):
            shape=(r["task"],int(r["prompt_tokens"]))
            assert signatures.setdefault((model,pid),shape)==shape
        if r.get("seconds") and not name.startswith("mix"):
            assert float(r["seconds"])>0 and int(r["tokens"])>0
            assert int(r["prompt_tokens"])+int(r["tokens"])<=1024
            assert float(r["cap"]) in (0.,1.)
            if float(r["cap"]):assert int(r["prompt_tokens"])+int(r["tokens"])==1024
            if not partial:
                assert (r.get("accuracy") in ("1.0","0.0","0","1"))==(r["task"] not in ("chat","alpaca"))
        if r.get("ref_n"):assert 0<int(r["ref_n"])<=1024
        for task in (r["task"],"all")+(("graded",) if r["task"] not in ("chat","alpaca") else ()):
            block=bykey[model,task,name]
            assert (seed,pid) not in block
            block[seed,pid]=r
        versions[model,name].add(seed)

    devices=defaultdict(set)
    timed=set()
    for a in rows(folder/"audit.csv"):
        assert int(a["requests"])==(336 if a["seed"]=="2027" else 464)
        if a["role"]=="previous reference only":
            assert a["model"]=="qwen" and a["arm"]=="bf16" and not a["gpu_sha"]
            continue
        assert a["gpu_sha"] and len(a["code"])==len(a["source"])==64
        devices[a["model"],a["seed"]].add(a["gpu_sha"])
        if a["role"]=="timed":
            key=a["model"],a["seed"],a["arm"]
            assert key not in timed
            timed.add(key)
            assert partial or len(a["grade_sha"])==64
            arm=bykey[a["model"],"all",a["arm"]]
            assert sum(int(r["tokens"]) for (s,p),r in arm.items() if s==a["seed"])==int(a["tokens"])
    assert devices and all(len(ds)==1 for ds in devices.values())

    for (model,task,arm),block in bykey.items():
        if task!="all":continue
        for seed in versions[model,arm]:
            part=[r for (s,pid),r in block.items() if s==seed]
            expected=(dict(gsm8k=128,mbpp=128,alpaca=80) if seed=="2027"
                      else dict(gsm8k=128,humaneval=128,mbpp=128,chat=80))
            assert Counter(r["task"] for r in part)==expected
            if part[0].get("seconds") and not arm.startswith("mix"):
                assert (model,seed,arm) in timed
            for r in part:
                if r.get("exact_route"):
                    assert arm.startswith("route") and r["exact_route"] in {"0.0","1.0"}
                # Whole-request mixtures cap the realized *negative* log ratio.
                # Conditional KL accumulated on one random reference may exceed 2.
                if r.get("sample_kl") and arm in ("mixS","mixD"):
                    assert float(r["sample_kl"])<=2.+1.e-8
                if r.get("kl") and arm in ("sb05","sb","sb5","db","d4b","adapt","s64","s32","dbfast"):
                    cap={"sb05":.5,"sb5":5.}.get(arm,2.)
                    assert -1.e-8<=float(r["kl"])<=cap+1.e-6
                if r.get("max_log_ratio"):
                    assert 0<=float(r["max_log_ratio"])<=2.

    observed={}
    checks=0
    for a in rows(folder/"aggregate.csv"):
        key=a["model"],a["task"],a["method"]
        assert key not in observed
        block=bykey[key]
        seeds=set(a["seed_set"].split("/"))
        assert seeds==versions[key[0],key[2]]
        assert len(block)==len(seeds)*int(a["prompts"])
        names=set.intersection(*(set(k for k,v in r.items() if v) for r in block.values()))
        names-=set(("seed","model","task","method","prompt_id"))
        got={n:math.fsum(float(r[n]) for r in block.values())/len(block) for n in names}
        if "seconds" in got:
            got["tps"]=got["tokens"]/got["seconds"]
            if got.get("checks"):
                got["tau"]=got["tokens"]/got["checks"]
                got["decode_tau"]=(got["tokens"]-1)/got["checks"]
        if "ref_n" in got:got["kl_per_token"]=got["kl"]/got["ref_n"]
        if "outside" in got:
            got["outside_mass"]=got["outside"]/got["ref_n"]
            got["stop_abs_per_token"]=got["stop_abs"]/got["ref_n"]
        for k,v in got.items():eq(a[k],v,*key,k)
        observed[key]=got
        checks+=len(got)
    assert set(observed)==set(bykey)
    for r in rows(folder/"paired.csv"):
        k=r["model"],r["task"],r["method"]
        key=r["metric"]
        a=observed[k]
        assert all(math.isfinite(float(r[j])) for j in ("value","lo","hi"))
        assert float(r["lo"])<=float(r["hi"])
        if r["ref"]=="self":
            value=a[key]
        else:
            ref=k[0],k[1],r["ref"]
            assert bykey[k].keys()==bykey[ref].keys()
            b=observed[ref]
            if key=="speed":value=b["seconds"]/a["seconds"]
            elif key=="kl_diff":value=a["kl"]-b["kl"]
            elif key.endswith("_pp"):
                q=key[:-3]
                value=100*(a[q]-b[q])
            elif key.endswith("_ratio"):
                q="tokens" if key=="length_ratio" else key[:-6]
                value=a[q]/b[q]
            else:raise ValueError(key)
        eq(r["value"],value,*k,r["ref"],key)
        checks+=1
    print(folder.name,len(timed),"timed arms",len(devices),"model/seed blocks",checks,"verified statistics")


if __name__=="__main__":
    assert len(sys.argv)>1
    for arg in sys.argv[1:]:recompute(Path(arg))
