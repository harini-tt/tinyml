"""Attribute elapsed-time differences to tasks and to output count and rate.

All arms on the same prompts, seed set and board within seed.  This is
arithmetic accounting. A change in output content can also change the rate.
"""
from collections import defaultdict
import csv
import math
from pathlib import Path
import sys


def decompose(t0,n0,t1,n1):
    if min(t0,t1,n0,n1)<=0:
        raise ValueError("need positive times and lengths")
    a,b=t0/n0,t1/n1
    count=(n1-n0)*(b+a)/2
    rate=(n1+n0)*(b-a)/2
    assert math.isclose(count+rate,t1-t0,rel_tol=1e-10,abs_tol=1e-9)
    return count,rate


def compare(records,base,new):
    pairs=defaultdict(dict)
    for r in records:
        if r["method"] not in (base,new) or not r.get("seconds"):
            continue
        k=(r["model"],r["prompt_id"],r["seed"],r["task"])
        assert r["method"] not in pairs[k]
        pairs[k][r["method"]]=r
    groups=defaultdict(list)
    for (model,pid,seed,task),v in pairs.items():
        if len(v)!=2:continue
        assert v[base]["prompt_tokens"]==v[new]["prompt_tokens"]
        for g in (("all",task) if task in ("chat","alpaca") else ("all",task,"graded")):
            groups[model,g].append((seed,pid,v))
    for (model,g),data in sorted(groups.items()):
        seeds=sorted({s for s,p,v in data},key=int)
        n=len(seeds)
        transfer = {int(s) for s in seeds} == {2027}
        assert transfer or all(int(s) != 2027 for s in seeds)
        prompts=({"alpaca":80,"all":336,"graded":256} if transfer else
                 {"chat":80,"all":464,"graded":384}).get(g,128)
        assert len(data)==n*prompts and len({p for s,p,v in data})==prompts
        def total(arm,key):
            return math.fsum(float(v[arm][key]) for s,p,v in data)/n
        a,b=total(base,"seconds"),total(new,"seconds")
        A,B=total(base,"tokens"),total(new,"tokens")
        count,rate=decompose(a,A,b,B)
        yield dict(model=model,task=g,base=base,new=new,seed_set="/".join(seeds),
            prompts=prompts,time0=a,time1=b,tokens0=A,tokens1=B,tps0=A/a,tps1=B/b,
            added_seconds=b-a,output_count_component=count,seconds_per_token_component=rate,
            completion_ratio=a/b,throughput_ratio=(B/b)/(A/a))


def run(folder):
    with (folder/"per_prompt.csv").open() as f:
        records=list(csv.DictReader(f))
    rows=[]
    for a,b in (("s1","sb"),("direct1","db"),("db","sb"),("direct1","s1"),
                ("s64","adapt"),("s32","adapt"),("sb","s64"),("db","dbfast"),
                ("direct1","fd1"),("fd1","s1"),("s1","sg"),("dg","sg"),
                ("point1","inner1"),("routeF","routeS"),("routeD","routeS"),
                ("fd0","inner0"),("fd1","inner1"),("sb","routeS"),
                ("s1","inner1"),("dbfast","adapt"),("fdb","adapt")):
        rows.extend(compare(records,a,b))
    with (folder/"task_costs.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["base"]=="s1" and r["new"]=="sb" and r["task"] in ("all","graded","chat"):
            print(r["model"],r["task"],*(round(r[k],2) for k in
                  ("added_seconds","output_count_component","seconds_per_token_component")))


if __name__=="__main__":
    for arg in sys.argv[1:]:
        run(Path(arg))
