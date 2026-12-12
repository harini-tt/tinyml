"""Submit fixed open-loop arrivals to the real single-stream and concurrent native engines."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import random
from time import perf_counter
from uuid import uuid4

import numpy as np
from benchmarks.datasets import format_prompt, grade
from steve.utils import read_jsonl, write_json, write_jsonl
from sglang_engine.client import fill_request,parse_fill
from sglang_engine.runtime import sglang_runtime
from tools.engaging.backlog import ordered_tasks,start_engine
from tools.engaging.variant_oracle import check_variants
from tools.engaging import lane_arrivals, request_bursts
from tools.engaging.development import invoke
from tools.engaging_bench import check_records,configuration,digest,identity,monitor_gpu,panel

LOADS=(.5,1.1)

def select(past):
    for b in (2,4,8):
        if all(past[o]["w8-hier"]["seconds"]>=1.1*past[o][f"dflash-{b}"]["seconds"] for o in ("forward","reverse")):
            return b
    return None


def tasks():
    seen={r["prompt_id"] for r in ordered_tasks(True)}
    source=panel("confirmation")
    def rank(r):return hashlib.sha256(("open-loop-v1/"+r["prompt_id"]).encode()).digest()
    groups=[sorted([r for r in source if r["dataset"]==ds and r["prompt_id"] not in seen],key=rank)[:32]
            for ds in ("gsm8k","mbpp")]
    if [len(g) for g in groups]!=[32,32]:raise ValueError("Incomplete open-loop experiment")
    chosen=[r for pair in zip(*groups,strict=True) for r in pair]
    random.Random(44806).shuffle(chosen)
    return chosen


def arrivals(rate):
    if not 0<rate<100:raise ValueError("Invalid service rate")
    rng=random.Random(89347)
    gaps=[rng.expovariate(1.) for _ in range(63)]
    # Condition the 64-request trace on the specified average rate.
    return [0.,*(np.cumsum(gaps)*63/(sum(gaps)*rate)).tolist()]


def summarize(rows):
    arrivals_=[r["arrival_s"] for r in rows]
    end=np.array([r["return_s"]-r["arrival_s"] for r in rows])
    server=np.array([r["ttft_s"] for r in rows])
    jitter=np.array([r["dispatch_s"]-r["arrival_s"] for r in rows])
    if min(end)<=0 or min(server)<=0 or min(jitter)<-.001 or arrivals_[0]!=0 or arrivals_!=sorted(arrivals_):
        raise ValueError("Invalid scheduled or observed request times")
    peak=max(sum(s["dispatch_s"]<=r["dispatch_s"]<s["return_s"] for s in rows) for r in rows)
    return dict(p50_s=float(np.median(end)),p95_s=float(np.quantile(end,.95)),mean_s=float(end.mean()),
                server_first_p95_s=float(np.quantile(server,.95)),max_dispatch_lateness_s=float(jitter.max()),
                p95_dispatch_lateness_s=float(np.quantile(jitter,.95)),peak_outstanding=peak,
                drain_s=max(r["return_s"] for r in rows),mean_cached_tokens=float(np.mean([r["cached_tokens"] for r in rows])),
                tokens=sum(r["completion_tokens"] for r in rows))


def worker(out,rep,gpu,method,stage,rate,services=None):
    dest=out/stage/method
    two_lane=method=="r3-hier-2"
    turnover=stage.startswith("guard-turnover")
    opts={}
    if two_lane:
        opts=dict(hier_concurrency=2,fixed_rounds=3,lane_trace=dest/"cycles.jsonl" if stage=="guard-turnover-traced" else None)
    rt,engine,batch=start_engine("w8-hier" if two_lane else method,rep,gpu,dest,**opts)
    guarding=stage in ("guard","guard-bursts") or turnover
    burst = services is not None and stage != "guard"
    cohort=ordered_tasks()[:8] if guarding else (request_bursts.paired_tasks() if burst else tasks())
    schedule=[0.]*len(cohort) if guarding or burst else arrivals(rate)
    if turnover:
        schedule=[0., .015, .045, .080, .10, .14, .20, .24]
    requests=[]
    for i,task in enumerate(cohort):
        hist=rt.encode(format_prompt(task),False)
        cap=(64,48,1,2,32,40,16,24)[i] if guarding else 1024-len(hist)
        if turnover:
            cap=(160,16,32,24,128,32,48,24)[i]
        requests.append((task,fill_request(hist,cap,rt.eos_token_ids),cap))
    try:
        warm=[rt.encode(f"Give an example of velocity on train {i}.",False) for i in range(batch)]
        engine.generate(input_ids=[list(x) for x in warm],sampling_params=[fill_request(x,16,rt.eos_token_ids)["sampling_params"] for x in warm])
        engine.flush_cache()
        async def wave(entries,scheduled):
            start=perf_counter()
            async def one(i,entry):
                task,request,cap=entry
                deadline=start+scheduled[i]
                while (delay:=deadline-perf_counter())>0:
                    await asyncio.sleep(delay)
                rid=uuid4().hex
                sent=perf_counter()-start
                raw=await engine.async_generate(**request,rid=rid)
                returned=perf_counter()-start
                r=parse_fill(raw,rt.eos_token_ids)
                ids=list(r.tokens)
                if (r.request_id!=rid or r.cached_tokens is None or r.first_token_s is None or not 0<len(ids)<=cap
                    or set(ids[:-1]) & rt.eos_token_ids or len(ids)<cap and ids[-1] not in rt.eos_token_ids):
                    raise ValueError("Missing native response, cache telemetry or valid stopping")
                return dict(prompt_id=task["prompt_id"],dataset=task["dataset"],request_ids=[rid],status="ok",
                    backend={"synthetic":False},arrival_s=scheduled[i],dispatch_s=sent,return_s=returned,latency_s=returned-sent,
                    ttft_s=r.first_token_s,cached_tokens=r.cached_tokens,rounds=r.rounds,generation_budget=cap,
                    completion_tokens=len(ids),token_ids=ids)
            return await asyncio.gather(*(one(i,entry) for i,entry in enumerate(entries)))
        with monitor_gpu(dest/"gpu.csv"):
            if burst:
                rows=[]
                for i in range(0,len(requests),2):
                    pair=requests[i:i+2]
                    engine.flush_cache()
                    gap=(.02 if i%4 else 0.) if guarding else rate*services[pair[0][0]["prompt_id"]]
                    result=engine.loop.run_until_complete(wave(pair,[0.,gap]))
                    enc=[entry[1]["input_ids"] for entry in pair]
                    common=next((k for k,(a,b) in enumerate(zip(*enc)) if a!=b),min(map(len,enc)))
                    for row in result:
                        row.update(pair=i//2,common_input=common)
                    rows.extend(result)
                request_bursts.analyze(rows,expected_pairs=4 if guarding else 32)
            else:
                rows=engine.loop.run_until_complete(wave(requests,schedule))
        for row,task in zip(rows,cohort,strict=True):
            row["completion"]=rt.decode(row["token_ids"])
            row["correct"]=grade(task,row["completion"])
        check_records(rows,[t["prompt_id"] for t in cohort])
        if sum(r["rounds"] for r in rows)==0:raise ValueError("No native speculative verification")
        if stage=="guard" and summarize(rows)["peak_outstanding"]<batch:raise ValueError("Concurrency smoke was serial")
        write_jsonl(dest/"records.jsonl",rows)
    finally:
        engine.shutdown()
        rt.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--replica",required=True,type=Path)
    p.add_argument("--backlog",required=True,type=Path)
    p.add_argument("--worker",nargs=2)
    p.add_argument("--rate",type=float,default=1.)
    p.add_argument("--grade",type=Path)
    p.add_argument("--burst-source",type=Path)
    p.add_argument("--service-times",type=Path)
    p.add_argument("--lanes-source",type=Path)
    a=p.parse_args()
    out,rep=a.out.resolve(),a.replica.resolve()
    if a.lanes_source and a.burst_source:raise ValueError("Select one workload design")
    if bool(a.burst_source) != bool(a.service_times):
        raise ValueError("Both prior arrival trace and task service times are required")
    cohort=request_bursts.paired_tasks() if a.burst_source else tasks()
    services={r["prompt_id"]:r["latency_s"] for r in read_jsonl(a.service_times)} if a.service_times else None
    if a.grade:
        from tools.engaging_grade import publish_grades
        timed=json.loads((out/"results.json").read_text())
        files={s+"-"+m:out/s/m/"records.jsonl" for s,table in timed.items() for m in table}
        scores=lambda tab:{k:{d:sum(r["correct"] for r in rs if r["dataset"]==d) for d in ("gsm8k","mbpp")} for k,rs in tab.items()}
        publish_grades(a.grade.resolve(strict=True),out,"confirmation",files,scores,task_ids=[r["prompt_id"] for r in cohort])
        return
    if a.worker:
        proof=json.loads((out/"gpu-smoke-passed.json").read_text())["identity"]
        if proof["job"]!=os.environ["SLURM_JOB_ID"]:raise ValueError("Wrong native allocation")
        os.environ["TINYML_GPU_UUID"]=proof["uuid"]
        worker(out,rep,proof["gpu"],*a.worker,a.rate,services)
        return
    past=json.loads(a.backlog.read_text())
    b=select(past)
    if b is None:raise ValueError("Previous waiting backlog did not pass the rule")
    previous=request_bursts.idle_gate(a.burst_source) if a.burst_source else None
    if previous and (not previous["advance"] or set(p["prompt_id"] for p in cohort)&set(p["prompt_id"] for p in tasks())):
        raise ValueError("Burst gate or task disjointness failed")
    out.mkdir(parents=True)
    invoke(["tools.engaging_bench","smoke","--out",str(out),"--replica",str(rep)],out/"gate.log")
    proof=json.loads((out/"gpu-smoke-passed.json").read_text())["identity"]
    if proof!=identity(rep) or proof["gpu"]!="NVIDIA RTX A6000":raise ValueError("Wrong source hardware")
    capacity=64/sum(past[o]["w8-hier"]["seconds"] for o in ("forward","reverse"))
    methods=("w8-early-hier",f"w8-direct-{b}","w8-direct-1")
    if a.lanes_source:
        width=lane_arrivals.selected_width(json.loads(a.lanes_source.read_text()))
        methods=("r3-hier-2","w8-early-hier",f"w8-direct-{width}",f"w8-direct-{b}")
        if len(set(methods))!=4:raise ValueError("Expected distinct direct concurrency controls")
    write_json(out/"design.json",dict(batch=b,cases=methods,lanes_sha256=digest(a.lanes_source) if a.lanes_source else None,calibration_capacity=capacity,source_sha256=digest(a.backlog),
        ids=[p["prompt_id"] for p in cohort],loads=request_bursts.GAPS if previous else LOADS,script_sha256=digest(Path(__file__)),
        idle_gate=previous, service_sha256=digest(a.service_times) if previous else None,
        arrival_sha256=digest(a.burst_source/"results.json") if previous else None))
    def measure(m,stage,rate):
        dest=out/stage/m
        dest.mkdir(parents=True)
        invoke(["tools.engaging.arrival_load","--out",str(out),"--replica",str(rep),"--backlog",str(a.backlog),
                *(["--burst-source",str(a.burst_source),"--service-times",str(a.service_times)] if previous else []),
                *(["--lanes-source",str(a.lanes_source)] if a.lanes_source else []),
                "--worker",m,stage,"--rate",str(rate)],dest/"run.log")
        log=(dest/"run.log").read_text()
        w8="tinyml draft W8 ready" in log and any(m in log for m in ("tinyml draft W8 graph sampler installed","tinyml draft W8 eager sampler used"))
        if m=="r3-hier-2" and stage.startswith("guard") and "tinyml fixed-round BF16 verification active: lanes=2 rounds=3" not in log:
            raise ValueError("Two-lane hierarchical verification did not activate")
        if w8!=m.startswith("w8-direct") or ("(mode=hier)" in log)!=(m.endswith("-hier") or m=="r3-hier-2"):
            raise ValueError("Wrong learned draft head or hierarchy activation")
        return read_jsonl(dest/"records.jsonl")
    guard={m:measure(m,"guard",1.) for m in methods}
    if a.lanes_source:
        native="r3-hier-2"
        for stage in ("guard-turnover-traced","guard-turnover"):
            guard[stage]=measure(native,stage,1.)
        cycles=read_jsonl(out/"guard-turnover-traced"/native/"cycles.jsonl")
        write_json(out/"turnover.json",lane_arrivals.check_turnover(guard["guard-turnover-traced"],cycles))
    study,trial=configuration("bf16","smoke",rep,proof["gpu"],out)
    rt=sglang_runtime(trial.experiment,study)
    try:
        checks=check_variants(guard,rt,{r["prompt_id"]:r for r in ordered_tasks()},
                              {m:("dflash" if m.startswith("w8-direct") else "hier-exact") for m in guard})
    finally:rt.close()
    write_json(out/"arrival-smoke.json",checks)
    if previous:
        burst_guards={m:measure(m,"guard-bursts",1.) for m in methods}
        oracle=sglang_runtime(trial.experiment,study)
        try:
            replay=check_variants(burst_guards,oracle,{r["prompt_id"]:r for r in ordered_tasks()},
                                 {m:("hier-exact" if m.endswith("-hier") else "dflash") for m in methods})
        finally:
            oracle.close()
        write_json(out/"burst-smoke.json",replay)
    timed={}
    levels=request_bursts.GAPS if previous else LOADS
    for order,method_order,load_order in (("forward",methods,levels),("reverse",methods[::-1],levels[::-1])):
        for load in load_order:
            stage=f"{order}-{load}"
            if previous:
                timed[stage]={m:request_bursts.analyze(measure(m,stage,load)) for m in method_order}
            else:
                timed[stage]={m:summarize(measure(m,stage,capacity*load)) for m in method_order}
    write_json(out/"results.json",timed)

if __name__=="__main__":
    main()
