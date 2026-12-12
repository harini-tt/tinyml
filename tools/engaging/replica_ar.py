"""Cross target precision and the presence of the trained drafter on the same problems."""

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path

from steve.config import Experiment, Schedule
from benchmarks.datasets import format_prompt
from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run
from sglang_engine.runtime import sglang_runtime
from tools.engaging.development import invoke
from tools.engaging_bench import MODEL, check_records, configuration, digest, identity, monitor_gpu, panel
from tools.engaging_stats import comparison

ROLES = {"bf16": "target", "replica-dflash": "inner", "replica-ar": "replica", "dflash": "target_drafted"}
PAIRS = (("dflash", "bf16"), ("replica-dflash", "replica-ar"), ("replica-ar", "bf16"),
         ("replica-dflash","dflash"))


def setup(method, stage, replica, gpu, folder):
    name = "bf16" if method == "replica-ar" else method
    study, trial = configuration(name, stage, replica, gpu, folder)
    if method == "replica-ar":
        trial = replace(trial, experiment=Experiment(MODEL,"replica_ar",replica_precision="nvfp4"), schedule=Schedule())
    return study, trial


def verify_server(rows, method, replica):
    role = ROLES[method]
    for r in rows:
        servers = r["backend"]["servers"]
        if set(servers) != {role}:
            raise ValueError("More than one token-producing server")
        options = servers[role]["argv"]
        drafted = method in ("dflash","replica-dflash")
        quantized = method.startswith("replica-")
        if ("--speculative-algorithm" in options) != drafted or ("--quantization" in options) != quantized:
            raise ValueError("Unexpected speculation or quantization setting")
        if drafted and options[options.index("--speculative-algorithm")+1].lower() != "dflash":
            raise ValueError("Wrong draft algorithm")
        if quantized and (options[options.index("--quantization")+1] != "compressed-tensors"
                          or options[options.index("--model-path")+1] != str(replica)):
            raise ValueError("Wrong packed checkpoint")
        if servers[role]["env"].get("TINYML_HIER_MODE") not in ("off", None):
            raise ValueError("Unexpected hierarchy activation")


def score_replica(rep, info, out, tables):
    study, trial = setup("replica-ar","smoke",rep,info["gpu"],out)
    runtime = sglang_runtime(trial.experiment, study)
    problems = {p["prompt_id"]:p for p in panel("smoke")}
    result = {}
    try:
        engine = runtime.engine(trial.experiment)
        eos = runtime.eos_token_ids
        for method, rows in tables.items():
            all_gaps = []
            for r in rows:
                history = tuple(runtime.encode(format_prompt(problems[r["prompt_id"]]),False))
                tokens = tuple(r["token_ids"])
                if any(t in eos for t in tokens[:-1]) or tokens[-1] not in eos and len(tokens) != r["generation_budget"]:
                    raise ValueError("Replica stopping mismatch")
                scored = engine.score(history,tokens,5).rows[:-1]
                if len(scored) != len(tokens):
                    raise ValueError("Replica oracle rows misaligned")
                gaps = [max(s for _,s in p.top) - p.candidate_logprob for p in scored]
                if any(not math.isfinite(g) or g > .2501 or g < -.0001 for g in gaps):
                    raise ValueError(f"Replica actual-history smoke failed for {method}/{r['prompt_id']}: {max(gaps)}")
                all_gaps.extend(gaps)
            result[method] = dict(tokens=len(all_gaps),max_gap=max(all_gaps))
        bad = (tokens[0] + 71001) % 151600
        step = engine.score(history,(bad,),5).rows[0]
        penalty = max(s for _,s in step.top) - step.candidate_logprob
        if penalty <= 1.25:
            raise ValueError("Perturbed replica token escaped the smoke")
        result["negative_gap"] = penalty
    finally:
        runtime.close()
    return result


def compare(tables):
    return {a+"_vs_"+b:comparison(tables[b],tables[a]) for a,b in PAIRS}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--replica",type=Path)
    p.add_argument("--worker",nargs=2,metavar=("METHOD","PHASE"))
    p.add_argument("--grade",type=Path)
    args=p.parse_args()
    out=args.out.resolve()
    if args.grade:
        from tools.engaging_grade import publish_grades

        timed=json.loads((out/"paired.json").read_text())
        def rerun(tables):
            new=compare(tables)
            if any(new[n][d]["completion_time_speedup"]!=v["completion_time_speedup"] for n,z in timed.items() for d,v in z.items()):
                raise ValueError("Grading changed the timing")
            return new
        files={m:out/"evaluation"/m/"method/records.jsonl" for m in ROLES}
        publish_grades(args.grade.resolve(),out,"evaluation",files,rerun)
        return
    rep=args.replica.resolve()
    if args.worker:
        method,stage=args.worker
        info=json.loads((out/"gpu-smoke-passed.json").read_text())["identity"]
        if info["job"]!=os.environ["SLURM_JOB_ID"]:
            raise ValueError("Allocation changed")
        os.environ["TINYML_GPU_UUID"]=info["uuid"]
        folder=out/stage/method
        study,trial=setup(method,stage,rep,info["gpu"],folder)
        rows=panel(stage)
        with monitor_gpu(folder/"gpu.csv"):
            counts=run([trial],rows,study,"sglang",str(folder/"method"))
        if counts!={"ok":len(rows),"error":0,"unsupported":0}:
            raise ValueError(counts)
        return
    out.mkdir(parents=True)
    invoke(["tools.engaging_bench","smoke","--replica",str(rep),"--out",str(out)],out/"gate.log")
    info=identity(rep)
    if info!=json.loads((out/"gpu-smoke-passed.json").read_text())["identity"]:
        raise ValueError("Packed checkpoint or hardware changed")
    order=list(ROLES)
    if "H200" in info["gpu"]:
        order.reverse()
    write_json(out/"design.json",dict(order=order,script_sha256=digest(Path(__file__)),stage="evaluation"))
    def measure(method,phase):
        folder=out/phase/method
        folder.mkdir(parents=True)
        invoke(["tools.engaging.replica_ar","--replica",str(rep),"--out",str(out),"--worker",method,phase],folder/"run.log")
        rows=read_jsonl(folder/"method/records.jsonl")
        check_records(rows,[r["prompt_id"] for r in panel(phase)])
        verify_server(rows,method,rep)
        return rows
    # The existing six-method gate already includes the learned head on Q. Score it and the new AR arm against Q.
    guards={"replica-dflash":read_jsonl(out/"smoke/replica-dflash/records.jsonl"),"replica-ar":measure("replica-ar","smoke")}
    write_json(out/"replica-reference-smoke.json",score_replica(rep,info,out,guards))
    timed={m:measure(m,"evaluation") for m in order}
    write_json(out/"paired.json",compare(timed))


if __name__=="__main__":
    main()
