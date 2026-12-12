"""Measure early-verification work and elapsed time under exact and relaxed BF16 acceptance."""

import argparse
import json
import os
from pathlib import Path

from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run, validate_manifest
from sglang_engine.runtime import sglang_runtime
from tools.engaging.development import invoke
from tools.engaging.trace_metrics import summarize
from tools.engaging.variant_oracle import check_variants
from tools.engaging_bench import METHODS, check_records, configuration, digest, identity, panel
from tools.engaging_pilot import POLICIES
from tools.engaging_stats import comparison

CASES = {
    "exact-fixed": ("hier-exact", False), "relaxed-early": ("hier-relaxed", True),
    "exact-early": ("hier-exact", True), "relaxed-fixed": ("hier-relaxed", False),
}


def setup(case, stage, replica, gpu, location):
    m, early = CASES[case]
    guard = stage.startswith("guard")
    study, trial = configuration(m, "smoke" if guard else "timing", replica, gpu, location)
    env = study["sglang"]["extra_env"]
    for k in ("TINYML_HIER_TRACE", "TINYML_HIER_MARGIN", "TINYML_HIER_TIMING"):
        env.pop(k, None)
    if early:
        env.update(POLICIES["cumulative-risk"])
    if stage.endswith("traced"):
        env["TINYML_HIER_TRACE"] = str(location / "cycles.jsonl")
    rows = panel("smoke" if guard else "timing")
    validate_manifest(rows, trial.phase, study)
    return study, trial, rows


def recompute(out):
    timed, details = {}, {}
    for case,(method,_) in CASES.items():
        table = {}
        for mode in ("timed","traced"):
            root = out / mode / case
            table[mode] = read_jsonl(root / "method/records.jsonl")
            check_records(table[mode],[p["prompt_id"] for p in panel("timing")])
        trace = read_jsonl(out/"traced"/case/"cycles.jsonl")
        stats = summarize(table["traced"],trace,METHODS[method][3])
        timed[case] = table["timed"]
        details[case] = dict(metrics=stats["metrics"],proof=stats["proof"],
            matching_trace_and_fast=sum(a["token_ids"]==b["token_ids"] for a,b in zip(table["timed"],table["traced"],strict=True)),
            trace_sha256=digest(out/"traced"/case/"cycles.jsonl"),records_sha256=digest(out/"timed"/case/"method/records.jsonl"))
    pairs = {mode:comparison(timed[mode+"-fixed"],timed[mode+"-early"]) for mode in ("exact","relaxed")}
    rel = pairs["relaxed"]
    advance = rel["all"]["completion_time_speedup"]["estimate"]>=1.03 and all(
        rel[d]["completion_time_speedup"]["estimate"]>=.97 for d in ("gsm8k","humaneval"))
    return dict(pairs=pairs,details=details,advance_relaxed=advance)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replica",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--worker",nargs=2,metavar=("CASE","STAGE"))
    args=p.parse_args()
    out=args.out.resolve()
    base=args.replica.resolve()
    if args.worker:
        case,stage=args.worker
        ident=json.loads((out/"gpu-smoke-passed.json").read_text())["identity"]
        if ident["job"]!=os.environ["SLURM_JOB_ID"]:
            raise ValueError("Allocation changed")
        os.environ["TINYML_GPU_UUID"]=ident["uuid"]
        dest=out/stage/case
        study,trial,rows=setup(case,stage,base,ident["gpu"],dest)
        counts=run([trial],rows,study,"sglang",str(dest/"method"))
        if counts!={"ok":len(rows),"unsupported":0,"error":0}:
            raise ValueError(counts)
        return
    out.mkdir(parents=True)
    for case in CASES:
        for stage in ("guard-fast","guard-traced","timed","traced"):
            setup(case,stage,base,"preflight",out/stage/case)
    invoke(["tools.engaging_bench","smoke","--replica",str(base),"--out",str(out)],out/"gate.log")
    ident=identity(base)
    if ident!=json.loads((out/"gpu-smoke-passed.json").read_text())["identity"]:
        raise ValueError("Source or GPU changed")
    write_json(out/"design.json",dict(cases=CASES,policy=POLICIES["cumulative-risk"],source=digest(Path(__file__)),
        advance="Relaxed untraced 32-prompt time ratio >=1.03 and both domain ratios >=0.97"))
    def measure(case,stage):
        dest=out/stage/case
        dest.mkdir(parents=True)
        invoke(["tools.engaging.risk_tolerance","--replica",str(base),"--out",str(out),"--worker",case,stage],dest/"run.log")
        rows=read_jsonl(dest/"method/records.jsonl")
        check_records(rows,[p["prompt_id"] for p in panel("smoke" if stage.startswith("guard") else "timing")])
        if " constructed over " not in (dest/"run.log").read_text():
            raise ValueError("Native worker did not activate")
        return rows
    guards={}
    policies={}
    for case in ("exact-early","relaxed-early"):
        for stage in ("guard-fast","guard-traced"):
            key=case+"-"+stage
            guards[key]=measure(case,stage)
            policies[key]=CASES[case][0]
            if stage=="guard-traced":
                summarize(guards[key],read_jsonl(out/stage/case/"cycles.jsonl"),METHODS[policies[key]][3])
    study,trial=configuration("bf16","smoke",base,ident["gpu"],out)
    oracle=sglang_runtime(trial.experiment,study)
    try:
        result=check_variants(guards,oracle,{p["prompt_id"]:p for p in panel("smoke")},policies)
    finally:
        oracle.close()
    write_json(out/"risks-smoke.json",result)
    for stage,order in (("timed",tuple(CASES)),("traced",tuple(reversed(CASES)))):
        for case in order:
            measure(case,stage)
    write_json(out/"risk-tolerance.json",recompute(out))


if __name__=="__main__":
    main()
