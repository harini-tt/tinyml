"""Build and compare an activation-calibrated NVFP4 replica after a native B200 kernel pilot."""

import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from steve.utils import read_jsonl, write_json
from sglang_engine import CHECKPOINTS
from sglang_engine.prepare import replica_plan,run_replica
from tools.engaging_bench import MAN,MODEL,TARGET,check_records,digest,identity,panel
from tools.engaging_replica import check_packed_weights,quant_smoke,require_gpu
from tools.engaging.development import invoke,timed_case
from tools.engaging_stats import comparison

ROLES=("replica-dflash","hier-exact","hier-relaxed")


def read(path):
    return json.loads(path.read_text())


def activation_layout(directory):
    from safetensors import safe_open
    cfg=read(directory/"config.json")
    n=cfg["num_hidden_layers"]
    linears=("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj")
    values={}
    for fp in directory.glob("*.safetensors"):
        with safe_open(fp,framework="pt",device="cpu") as f:
            for name in f.keys():
                if name.endswith(".input_global_scale"):
                    parts=name.split(".")
                    key=int(parts[parts.index("layers")+1]),parts[-2]
                    val=float(f.get_tensor(name).item())
                    if key in values or not math.isfinite(val) or val<=0:
                        raise ValueError("Duplicate or invalid global activation scale")
                    values[key]=val
    if set(values)!={(i,m) for i in range(n) for m in linears}:
        raise ValueError("Expected a calibrated activation scale for all seven projections per layer")
    for i in range(n):
        for family in (("q_proj","k_proj","v_proj"),("up_proj","gate_proj")):
            if len({values[i,z] for z in family})!=1:
                raise ValueError("Fused projections disagree on the shared input's activation scale")
    return dict(layers=n,activation_scales=len(values),fused_checks=n*2,
                min_scale=min(values.values()),max_scale=max(values.values()))


def passed_kernel(d):
    cells=[r for r in d["rows"] if r["m"]==16]
    sums=d["sums_ms"]["16"]
    return bool(d["advance_w4a4"] and d["gpu"]=="NVIDIA B200" and len(cells)==2 and
                sums["w4a16"]/sums["w4a4"]>=1.15 and all(r["median_ms"]["w4a4"]<=r["median_ms"]["w4a16"] for r in cells))


def pack(base, dest):
    require_gpu()
    meta=read(base/"sglang_engine_prepare.json")
    corpus=base.parent/"q276-tokens.jsonl"
    ids=[r["prompt_id"] for r in read_jsonl(MAN/"quantcal.jsonl")]
    if meta["calibration_prompt_ids"]!=ids or len(ids)!=276 or digest(corpus)!=meta["calibration_file_sha256"]:
        raise ValueError("Wrong q276 calibration")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)
        quant_smoke(stage,"fp4")
        plan=replica_plan(dict(target=TARGET,revision=CHECKPOINTS[TARGET]),MODEL,"nvfp4",stage,calibration=str(corpus),
                          nvfp4_activations="fp4",algorithm="gptq",samples=276,max_seq_length=1024,tag="q276-a4")
        directory=Path(plan.output)
        directory.mkdir()
        run_replica(plan)
        learned=read(directory/"sglang_engine_prepare.json")
        if learned["plan"]["scheme"]!="NVFP4" or learned["calibration_prompt_ids"]!=ids or learned["calibration_file_sha256"]!=meta["calibration_file_sha256"]:
            raise ValueError("The W4A4 pack does not match the parent calibration")
        write_json(directory/"activation-layout.json",dict(weights=check_packed_weights(directory),activations=activation_layout(directory),
                    fixture=read(stage/"quant-smoke-passed.json"),calibration=digest(corpus)))
        directory.rename(dest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("pack","pilot","worker"))
    p.add_argument("--state",type=Path,required=True)
    p.add_argument("--kernel",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--label",choices=("a16","a4"))
    p.add_argument("--method",choices=ROLES)
    args=p.parse_args()
    if not passed_kernel(read(args.kernel)):raise ValueError("Native B200 kernel missed its threshold")
    state=args.state
    base=state/"q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt"
    dest=state/"blackwell-activation/q276-a4"
    if args.mode=="pack":
        dest.parent.mkdir(exist_ok=True)
        if dest.exists():
            if activation_layout(dest)!=read(dest/"activation-layout.json")["activations"]:raise ValueError("Invalid existing activation scales")
        else:pack(base,dest)
        return
    out=args.out
    reps={"a16":base,"a4":dest}
    if args.mode=="worker":
        proof=read(out/args.label/"gpu-smoke-passed.json")["identity"]
        if proof["job"]!=os.environ["SLURM_JOB_ID"]:raise ValueError("Wrong GPU allocation")
        os.environ["TINYML_GPU_UUID"]=proof["uuid"]
        timed_case(reps[args.label],out/args.label/args.method,args.method,0,proof["gpu"])
        return
    out.mkdir(parents=True)
    for label,rep in reps.items():
        loc=out/label
        loc.mkdir()
        invoke(["tools.engaging_bench","smoke","--out",str(loc),"--replica",str(rep)],loc/"smoke.log")
        proof=read(loc/"gpu-smoke-passed.json")["identity"]
        if proof!=identity(rep) or proof["gpu"]!="NVIDIA B200":raise ValueError("Incorrect B200 smoke binding")
    results={}
    ids=[r["prompt_id"] for r in panel("timing")]
    for i,m in enumerate(ROLES):
        tab={}
        for label in (("a16","a4") if i%2==0 else ("a4","a16")):
            loc=out/label/m
            loc.mkdir()
            invoke(["tools.engaging.blackwell_activations","worker","--state",str(state),"--out",str(out),"--kernel",str(args.kernel),"--method",m,"--label",label],loc/"run.log")
            tab[label]=read_jsonl(loc/"method/records.jsonl")
            check_records(tab[label],ids)
        results[m]=comparison(tab["a16"],tab["a4"])
    exact=results["hier-exact"]
    advance=exact["all"]["completion_time_speedup"]["estimate"]>=1.03 and all(exact[k]["completion_time_speedup"]["estimate"]>=.95 for k in ("gsm8k","humaneval"))
    write_json(out/"development.json",dict(pairs=results,advance=advance,kernel_sha256=digest(args.kernel)))
    if advance:
        invoke(["tools.engaging.confirm_variant","--base",str(base),"--variant",str(dest),"--out",str(out/"fresh"),"--panel","confirmation"],out/"fresh.log")


if __name__=="__main__":
    main()
