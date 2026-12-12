"""Cross the source of prompt KV and DFlash hidden features, with native endpoint controls."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil

import numpy as np

from steve.utils import read_jsonl, write_json
from tools.engaging.context_sweep import CACHE, LENGTHS
from tools.engaging.development import invoke
from tools.engaging.prefill_panel import qualifies
from tools.engaging_bench import check_trace, digest, identity

ORDER = ("production-seeded","replica-bf16","bf16-replica","production-ordinary","bf16-bf16","replica-replica")


def source_env(name, guard):
    os.environ.pop("TINYML_HIER_PREFILL_COMPONENTS", None)
    os.environ.pop("TINYML_HIER_TRACE", None)
    arm = "ordinary" if name == "production-ordinary" else "seeded-checked" if guard else "seeded"
    os.environ["TINYML_PREFILL_STUDY_ARM"] = arm
    if not name.startswith("production-"):
        os.environ["TINYML_HIER_PREFILL_COMPONENTS"] = name


def measure(out, replica, name, stage):
    source_env(name, stage=="guard")
    folder=out/name/stage/"hier-exact"
    folder.mkdir(parents=True)
    os.environ["TINYML_HIER_TRACE"]=str(folder/"cycles.jsonl")
    invoke(["tools.engaging.context_sweep","--out",str(out/name),"--replica",str(replica),
            "--worker","hier-exact",stage],folder/"run.log")
    log=(folder/"run.log").read_text()
    diag=not name.startswith("production-")
    if diag!=("tinyml dual-forward prompt sources=" in log):
        raise ValueError("Wrong diagnostic forward mode")
    if diag and f"tinyml dual-forward prompt sources={name} checked={stage=='guard'}" not in log:
        raise ValueError("Selected sources were not applied in the live engine")
    marker=f"verified copies={stage=='guard'}"
    if (marker in log)!=(name!="production-ordinary"):
        raise ValueError("Wrong production path")


def rows_and_cycles(folder):
    rows=read_jsonl(folder/"records.jsonl")
    cycles=defaultdict(list)
    for c in read_jsonl(folder/"cycles.jsonl"):
        cycles[c["request"]].append(c)
    indexed={}
    for r in rows:
        key=r["prompt_id"],r["length"],r["cache"]
        cs=cycles[r["request_id"]]
        audit=dict(r,request_ids=[r["request_id"]],counters={"hierarchy_outer_checks":r["rounds"]})
        checks=check_trace([audit],cs,48)
        if key in indexed or not cs or checks["checks"]!=len(cs):
            raise ValueError("Missing or duplicate traced request")
        indexed[key]=(r,cs)
    return indexed


def metrics(tables):
    keys=set(tables[ORDER[0]])
    if len(keys)!=192 or any(set(rows)!=keys for rows in tables.values()):
        raise ValueError("The six arms must cover each locked task, length and cache state")
    out={}
    for n in LENGTHS:
        for cache in CACHE:
            task_keys=sorted(k for k in keys if k[1:]==(n,cache))
            if len(task_keys)!=32:raise ValueError("Incomplete context stratum")
            summaries={}
            valid={}
            for k in task_keys:
                if len({(rows[k][0]["input_sha256"],rows[k][0]["cached_tokens"],rows[k][0]["generation_budget"])
                        for rows in tables.values()})!=1:
                    raise ValueError("Different prefixes, cache or budgets")
            for name,table in tables.items():
                summaries[name]=dict(checks=[len(table[k][1]) for k in task_keys],
                    first_accepted=[table[k][1][0]["accepted"] for k in task_keys],
                    first_drafted=[table[k][1][0]["drafted"] for k in task_keys])
            def signature(record):
                row,cs=record
                return row["token_ids"],[(c["draft_ids"],c["accepted"],c["emitted"]) for c in cs]
            for ref,other in [("production-ordinary","replica-replica"),("production-seeded","bf16-bf16")]:
                valid[ref]=sum(signature(tables[ref][k])==signature(tables[other][k]) for k in task_keys)
            first_tokens=sum(len({table[k][0]["token_ids"][0] for table in tables.values()})==1 for k in task_keys)
            checks={}
            rng=np.random.default_rng(int(os.environ.get("TINYML_PREFILL_BOOTSTRAP_SEED", "20261128")))
            domains=[tables[ORDER[0]][k][0]["dataset"] for k in task_keys]
            groups=[np.flatnonzero(np.array(domains)==d) for d in sorted(set(domains))]
            draws=np.concatenate([rng.choice(g,size=(3000,len(g))) for g in groups],axis=1)
            for a,b in [("bf16-replica","replica-replica"),("bf16-bf16","replica-bf16"),
                        ("replica-bf16","replica-replica"),("bf16-bf16","bf16-replica")]:
                effects={}
                for m in ("checks","first_accepted","first_drafted"):
                    diff=np.array(summaries[a][m])-np.array(summaries[b][m])
                    effects[m]=dict(mean_change=float(diff.mean()),paired_95pct=np.quantile(diff[draws].mean(axis=1),[.025,.975]).tolist())
                checks[a+"_minus_"+b]=effects
            out[f"{n or 'natural'}-{cache}"]=dict(prompts=32,endpoint_identity=valid,common_first_token=first_tokens,
                endpoints_reproduce=min(*valid.values(),first_tokens)==32,
                totals={k:{m:sum(v) for m,v in row.items()} for k,row in summaries.items()},effects=checks)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--replica",required=True,type=Path)
    p.add_argument("--pilot",required=True,type=Path)
    a=p.parse_args()
    out,rep=a.out.resolve(),a.replica.resolve()
    if not qualifies(json.loads(a.pilot.read_text())):
        raise ValueError("Missing shared-prefill promotion")
    out.mkdir(parents=True)
    os.environ.pop("TINYML_PREFILL_STUDY_ARM",None)
    base=out/"native"
    base.mkdir()
    invoke(["tools.engaging_bench","smoke","--out",str(base),"--replica",str(rep)],base/"gate.log")
    proof=base/"gpu-smoke-passed.json"
    if json.loads(proof.read_text())["identity"]!=identity(rep):raise ValueError("Wrong decoder identity")
    write_json(out/"design.json",dict(order=ORDER,sha256=digest(Path(__file__)),pilot_sha256=digest(a.pilot)))
    direct=base/"guard/dflash"
    direct.mkdir(parents=True)
    invoke(["tools.engaging.context_sweep","--out",str(base),"--replica",str(rep),"--worker","dflash","guard"],direct/"run.log")
    for name in ORDER:
        arm=out/name
        (arm/"guard").mkdir(parents=True)
        shutil.copyfile(proof,arm/"gpu-smoke-passed.json")
        (arm/"guard/dflash").mkdir()
        shutil.copyfile(direct/"records.jsonl",arm/"guard/dflash/records.jsonl")
        measure(out,rep,name,"guard")
        rows_and_cycles(arm/"guard/hier-exact")
        source_env("production-ordinary",True)
        invoke(["tools.engaging.context_sweep","--out",str(arm),"--replica",str(rep),"--verify"],arm/"guard-replay.log")
    for name in ORDER:
        measure(out,rep,name,"forward")
    write_json(out/"components.json",metrics({k:rows_and_cycles(out/k/"forward/hier-exact") for k in ORDER}))


if __name__=="__main__":
    main()
