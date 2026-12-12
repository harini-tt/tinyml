"""Locate native L4 smoke failures, and require the original exact/relaxed gates before timing 4B."""
import argparse
import json
import math
import os
from pathlib import Path
from steve.config import Experiment
from benchmarks.datasets import format_prompt
from steve.utils import read_jsonl, write_json
from sglang_engine.runtime import sglang_runtime
from tools.engaging.development import invoke
from tools.engaging_bench import MODEL,METHODS,configuration,digest,identity,panel,check_records

def scores(files,dest,replica,gpu):
    prompts={p["prompt_id"]:p for p in panel("smoke")}
    study,trial=configuration("bf16","smoke-fast",replica,gpu,dest)
    rt=sglang_runtime(trial.experiment,study)
    results={}
    try:
        oracle=rt.engine(Experiment(MODEL,"bf16_ar"))
        for name,file in files.items():
            rows=read_jsonl(file)
            check_records(rows,list(prompts))
            events=[]
            seen=0
            method=name.removesuffix("-fast")
            for r in rows:
                pid=r["prompt_id"]
                ids=tuple(r["token_ids"])
                if set(ids[:-1]) & rt.eos_token_ids or (len(ids)!=r["generation_budget"] and ids[-1] not in rt.eos_token_ids):
                    raise ValueError("Incorrect termination")
                hist=rt.encode(format_prompt(prompts[pid]),False)
                vals=oracle.score(hist,ids,5).rows[:-1]
                if len(vals)!=len(ids):raise ValueError("Unaligned scores")
                for i,(choice,t) in enumerate(zip(ids,vals,strict=True)):
                    top,value=max(t.top,key=lambda v:v[1])
                    gap=value-t.candidate_logprob
                    if not math.isfinite(gap) or gap<-.0001:raise ValueError("Invalid verifier logprob")
                    bound=.25 if {choice,top} & rt.eos_token_ids else METHODS[method][2]+.25
                    if gap>bound+.0001:
                        events.append(dict(prompt_id=pid,position=i,choice=choice,argmax=top,gap=gap,bound=bound))
                seen+=len(ids)
            results[name]=dict(scored_tokens=seen,flags=events,raw_sha256=digest(file))
    finally:
        rt.close()
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--replica",type=Path,required=True)
    p.add_argument("--original-smoke",type=Path,required=True)
    a=p.parse_args()
    out,rep=a.out.resolve(),a.replica.resolve()
    out.mkdir(parents=True,exist_ok=True)
    os.environ.pop("TINYML_BENCH_4B_INVARIANT",None)
    original=identity(rep)
    if MODEL!="qwen3_4b" or original["gpu"]!="NVIDIA L4":
        raise ValueError("Expected a 4B checkpoint and L4")
    files={m:(a.original_smoke/("uninstrumented" if m.endswith("-fast") else "")/m.removesuffix("-fast")/"records.jsonl")
           for m in ("bf16","dflash","dflash-relaxed","hier-exact","hier-relaxed","hier-exact-fast","hier-relaxed-fast")}
    diagnosis=scores(files,out,rep,original["gpu"])
    write_json(out/"original-smoke-replay.json",dict(identity=original,source_files={k:str(v) for k,v in files.items()},results=diagnosis))
    os.environ["TINYML_BENCH_4B_INVARIANT"]="1"
    dest=out/"bf16-candidate"
    dest.mkdir()
    invoke(["tools.engaging_bench","one","--method","bf16","--stage","smoke-fast","--replica",str(rep),
            "--gpu",original["gpu"],"--out",str(dest)],dest/"generation.log")
    rows=read_jsonl(dest/"bf16/records.jsonl")
    for r in rows:
        cfg=r["backend"]["servers"]["target"]["resolved"]
        if not cfg["enable_deterministic_inference"] or not cfg["disable_radix_cache"] or cfg["attention_backend"]!="flashinfer":
            raise ValueError("Wrong baseline BF16 kernel configuration")
    candidate=scores({"bf16":dest/"bf16/records.jsonl"},out,rep,original["gpu"])
    write_json(out/"candidate-bf16-replay.json",dict(identity=identity(rep),results=candidate))
    if candidate["bf16"]["flags"]:
        raise ValueError("Batch-invariant plain BF16 failed the unchanged reference tolerance")
    for stage in ("smoke","evaluation"):
        invoke(["tools.engaging_bench",stage,"--replica",str(rep),"--out",str(out)],out/(stage+".log"))
    for m in METHODS:
        for row in read_jsonl(out/"evaluation-0"/m/"records.jsonl"):
            for srv in row["backend"]["servers"].values():
                cfg=srv["resolved"]
                if not cfg["enable_deterministic_inference"] or not cfg["disable_radix_cache"]:
                    raise ValueError("Unmatched 4B kernel or prefix-cache settings")
    write_json(out/"l4-panel-complete.json",dict(job=original["job"],paired_sha256=digest(out/"evaluation-0/paired.json")))

if __name__=="__main__":
    main()
