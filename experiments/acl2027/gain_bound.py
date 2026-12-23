"""Quantify the portion of the KL improvement implied by residual rejection.

One row contains the sums of the conditional divergences and TV distances
over one replay block. Group rows by prompt before computing intervals.
The proof needs p, r, and s on the *same* BF16 prefix, including the same
prompt prefill, and applies to the proportional fixed-slack rule only.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


DELTAS=(0.,.25,.5,1.,2.)


def panel_counts(seeds):
    """Keep the two evaluation panels separate, including bootstrap strata."""
    observed = {int(s) for s in seeds}
    if observed == {2027}:
        return {"gsm8k":128, "mbpp":128, "alpaca":80}
    if observed and observed <= {17,43,109}:
        return {"gsm8k":128, "mbpp":128, "humaneval":128, "chat":80}
    raise ValueError("Unknown seed or mixed panels")


def certified(delta,n,q,stop):
    """Jensen lower bound in nats for n positions with total q and stop L1 error."""
    assert delta>=0 and n>=1 and q>=-1.e-8 and stop>=0
    return -math.expm1(-delta)*max(0.,q-stop)+2*math.exp(-delta)*q*q/n


def extract(meta):
    from .request_analysis import obj, read, digest, replay_rows
    path=Path(meta["diagnostic"])/"shared"
    ref=Path(meta["reference"])
    reference={r["prompt_id"]:r for r in read(ref)}
    sizes = panel_counts([meta["seed"]])
    assert Counter(r["dataset"] for r in reference.values()) == sizes
    assert digest(ref)==obj(ref.parent/"complete.json")["records_sha256"]
    assert digest(path/"records.jsonl")==obj(path/"complete.json")["records_sha256"]
    config=obj(path/"configuration.json")["args"]
    assert config["kl"] and not config["native"] and not config.get("score_replay")
    assert config["model"]==dict(qwen="qwen3_8b",llama="llama31_8b")[meta["model"]]
    assert config["seed"]==int(meta["seed"])
    assert config["panel"]==("heldout" if int(meta["seed"])==2027 else "standard")
    rows={r["rid"]:r for r in read(path/"records.jsonl")}
    assert len(rows)==sum(sizes.values()) and set(dict(replay_rows(path,"shared",reference)))==set(reference)
    for row in read(path/"diagnostics.jsonl"):
        rec=rows[row["rid"]]
        stats=row["sums"]
        if row.get("prefill"):
            assert row["n"]==1 and max(map(abs,stats["r"]))<1e-10
            continue
        assert row["start"]>=1 and 0<row["n"]<=64
        out=dict(model=meta["model"],seed=meta["seed"],task=rec["dataset"],prompt_id=rec["prompt_id"],
                 start=row["start"],n=row["n"],stop=row["stop_abs"],kl_r=stats["r"][0],tv_r=stats["r"][2])
        for d in DELTAS:
            out[f"kl_{d:g}"],_,out[f"tv_{d:g}"]=stats["s"+str(d)]
        yield out


def load_csv(path):
    with path.open(newline="") as f:
        return [{k:v if k in ("prompt_id","task","model") else
                 int(v) if k in ("start","seed","n") else float(v)
                 for k,v in r.items()} for r in csv.DictReader(f)]


def aggregate(rows,*,draws=10000):
    rng=np.random.default_rng(20261223)
    out=[]
    for model in sorted({r["model"] for r in rows}):
        groups=defaultdict(list)
        for r in rows:
            if r["model"]==model:
                groups[r["seed"],r["prompt_id"]].append(r)
        seeds=sorted({k[0] for k in groups})
        pids=sorted({k[1] for k in groups})
        labels=[]
        for pid in pids:
            tasks={r["task"] for seed in seeds for r in groups[seed,pid]}
            assert len(tasks)==1
            labels.append(tasks.pop())
            for seed in seeds:
                ix=1
                for v in sorted(groups[seed,pid],key=lambda r:r["start"]):
                    assert v["start"]==ix and v["n"]>0
                    ix+=v["n"]
        assert Counter(labels)==panel_counts(seeds) and len(groups)==len(seeds)*len(pids)
        ids=[np.flatnonzero(np.array(labels)==t) for t in sorted(set(labels))]
        boot=np.hstack([rng.choice(ii,(draws,len(ii))) for ii in ids])
        def bounds(x):
            return np.quantile(x[boot].mean(axis=1),[.025,.975])
        for d in DELTAS:
            def measure(r):
                n=r["n"]
                q=r["tv_r"]-r[f"tv_{d:g}"]
                a=r["kl_r"]-r[f"kl_{d:g}"]
                floor=certified(d,n,q,r["stop"])
                assert -1.e-8<=q<=n+1.e-8
                assert a>=floor-1.e-8,(a,floor,r)
                return n,q,r["stop"],floor,a,r["kl_r"]
            x=np.array([[np.sum([measure(r) for r in groups[seed,pid]],axis=0)
                          for seed in seeds] for pid in pids]).mean(axis=1)
            n,q,stop,lower,gain,baseline=x.mean(axis=0)
            pooled=certified(d,n,q,stop)
            assert pooled<=lower+1e-8
            lo,hi=bounds(x[:,3]); ga,gb=bounds(x[:,4])
            out.append(dict(model=model,delta=d,trajectories=len(groups),seeds=len(seeds),
                            positions=round(n*len(groups)),blocks=sum(map(len,groups.values())),
                            rejection=q/n,stop_mass=stop/n,lower_pooled=pooled,
                            lower=lower,lower_lo=lo,lower_hi=hi,observed=gain,observed_lo=ga,observed_hi=gb,
                            bound_fraction=lower/gain,kl_replica=baseline,kl_steve=baseline-gain))
    return out


def dump(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--csv",type=Path)
    g.add_argument("--manifest",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if a.manifest:
        records=[r for m in json.loads(a.manifest.read_text()) for r in extract(m)]
        dump(a.out/"blocks.csv",records)
    else:
        records=load_csv(a.csv)
    result=aggregate(records)
    dump(a.out/"summary.csv",result)
    for r in result:
        print(r["model"],r["delta"],r["positions"],r["blocks"],*[round(r[k],5) for k in
             ("rejection","lower_pooled","lower","observed","bound_fraction")])
