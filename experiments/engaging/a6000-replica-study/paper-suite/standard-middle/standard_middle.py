"""Item 8: four middle weights on the locked, 464-prompt Standard paper panel."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
from time import monotonic, sleep

from config import load_study
from data import read_jsonl
from sglang_engine import exp2_runner as paper
from tools.engaging_stats import comparison

STANDARD_SHA = "e68e4977b32fbbe382eb0dca34c999e6138664a22a7f5b94fcb3b90b6d3b27ed"
COUNTS = {"gsm8k": 128, "humaneval": 128, "mbpp": 128, "chat": 80}
FORMATS = ("nvfp4","int4","int8","fp8")


def manifest(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != STANDARD_SHA:
        raise ValueError("Standard manifest checksum changed")
    rows = read_jsonl(path)
    if Counter(r["dataset"] for r in rows) != COUNTS or len({r["prompt_id"] for r in rows}) != 464:
        raise ValueError("Invalid Standard panel")
    return rows


def arms():
    base = paper.table1_arms()
    result = {k: base[k] for k in ("bf16","direct_stock_d0","direct_d0","direct_d1")}
    for delta in (0,1):
        for fmt in FORMATS:
            arm = replace(base[f"hier_d{delta}"], name=f"{fmt}_d{delta}",
                          replica_precision=fmt, time_traced_rounds=True)
            result[arm.name] = arm
    return result


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def profile(records, cycles, arm):
    trace = paper.summarize_hier_trace(records, cycles, width=arm.buffer_cap)
    requests = {r["request_id"]: r["dataset"] for r in records}
    by_dataset = defaultdict(list)
    for c in cycles:
        if c["request"] not in requests:
            continue  # The native runner also traces its disjoint warmup.
        times = c["replica_round_ms"]
        if (len(times) != len(c["round_tokens"]) or not all(math.isfinite(t) and t > 0 for t in times)
                or len(c["argmax_matches"]) != c["drafted"] or not all(type(t) is bool for t in c["argmax_matches"])
                or c["delta"] != arm.delta):
            raise ValueError(f"Invalid native trace for {arm.name}")
        by_dataset[requests[c["request"]]].append(c)
        by_dataset["all"].append(c)
    result = {}
    for ds, cells in by_dataset.items():
        calls = [v for c in cells for v in c["replica_round_ms"]]
        matches = sum(sum(c["argmax_matches"]) for c in cells)
        n = sum(c["drafted"] for c in cells)
        if n != trace[ds]["drafted"] or len(calls) != trace[ds]["inner_rounds"]:
            raise ValueError("Native trace and round profile disagree")
        result[ds] = dict(rounds=len(calls), mean_round_ms=sum(calls)/len(calls),
                          matches=matches, proposed=n, bf16_argmax_agreement=matches/n,
                          tokens_per_bf16_check=trace[ds]["tau_outer"])
    if "all" not in result:
        raise ValueError(f"No BF16 verification recorded for {arm.name}")
    return result


def evaluate(arm, study, prompts, out, *, smoke=False, trace=False):
    tracefile = out/"trace.jsonl" if trace else None
    rows, groups = paper._run_arm_subprocess(arm,study,prompts,out,manifest_sha=STANDARD_SHA,
                                            smoke=smoke,trace_path=tracefile)
    ids = [p["prompt_id"] for p in prompts]
    if ([r["prompt_id"] for r in rows] != ids or [g["prompt_ids"] for g in groups] != [[k] for k in ids]
            or any(r["status"] != "ok" or r["backend"]["synthetic"] or r["manifest_sha256"] != STANDARD_SHA
                   or r["completion_tokens"] != len(r["token_ids"]) or not r["latency_s"] > 0 for r in rows)):
        raise ValueError(f"Invalid native output for {arm.name}")
    meta = json.loads((out/"meta.json").read_text())
    env, argv = meta["env"],meta["argv"]
    if arm.hier_mode == "hier":
        expected = study["sglang"]["checkpoints"][f"qwen3_8b/replica/{arm.replica_precision}"]
        if (Path(argv[argv.index("--model-path")+1]).resolve() != Path(expected).resolve()
                or not argv[argv.index("--speculative-draft-model-path")+1].endswith("qwen3_8b-drafter-int4")
                or env["TINYML_HIER_SHARED_PREFILL"] != "1" or env["TINYML_HIER_TARGET"] != "Qwen/Qwen3-8B"
                or env["TINYML_HIER_TARGET_REVISION"] != study["models"]["qwen3_8b"]["revision"]
                or (env.get("TINYML_HIER_RISK_CAP") == "0.5") != arm.early_risk
                or ("TINYML_HIER_TIMING" in env) != trace):
            raise ValueError("Wrong middle, drafter, final verifier or measurement policy")
    summary = {"prompts":len(rows), "metrics":paper.summarize_speculative_records(rows,groups)}
    if trace:
        summary["profile"] = profile(rows,read_jsonl(tracefile),arm)
    return rows, summary


def replay(arm, study, prompts, out, timed):
    traced, report = evaluate(arm,study,prompts,out,trace=True)
    match = paper.compare_trace_to_timed(timed,traced)
    if match["mismatched_count"] or match["total"] != len(prompts):
        raise ValueError(f"{arm.name}: timed/trace token mismatch {match}")
    return {"replay":match, "profile":report["profile"]}


def run(args):
    import torch
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA L40S":
        raise ValueError("Expected exactly one NVIDIA L40S")
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    study = load_study(args.study)
    if study["hardware"] != "NVIDIA L40S" or study["batch_size"] != 1 or study["thinking"]:
        raise ValueError("Use the L40S paper study")
    models = args.models.resolve()
    for fmt in FORMATS:
        if fmt != "nvfp4":
            if not (models/fmt/"assembly.json").is_file():
                raise ValueError(f"Missing verified W8 assembly for {fmt}")
            study["sglang"]["checkpoints"][f"qwen3_8b/replica/{fmt}"] = str(models/fmt)
    rows = manifest(args.manifest)
    definitions = arms()
    gpu = dict(name=torch.cuda.get_device_name(0),uuid=str(torch.cuda.get_device_properties(0).uuid),
               job=os.environ["SLURM_JOB_ID"],torch=str(torch.__version__),cuda=torch.version.cuda)
    save(out/"identity.json",gpu)
    capped = paper.select_smoke_prompts(rows,"table1")
    checks = {}
    for name in ("bf16","fp8_d0","int4_d1","int8_d0","nvfp4_d0","direct_stock_d0","direct_d0",
                 "direct_d1","nvfp4_d1","int4_d0","fp8_d1","int8_d1"):
        arm = definitions[name]
        _, checks[name] = evaluate(arm,study,capped,out/"smoke"/name,smoke=True,trace=arm.hier_mode=="hier")
    save(out/"smoke-passed.json",checks)
    pilot = [next(r for r in rows if r["dataset"]==ds) for ds in COUNTS]
    records, early = {}, {}
    for name in ("bf16","direct_stock_d0","fp8_d0","int4_d1"):
        arm = definitions[name]
        records[name],early[name] = evaluate(arm,study,pilot,out/"pilot"/"timed"/name)
        if arm.hier_mode == "hier":
            early[name].update(replay(arm,study,pilot,out/"pilot"/"traced"/name,records[name]))
    div = paper._run_divergence(args.study,args.manifest,records,out/"pilot")
    evidence = dict(gpu=gpu,manifest_sha256=STANDARD_SHA,smoke_arms=list(checks),
                    prompt_ids=[r["prompt_id"] for r in pilot],pilot=early,divergence=div["summary"])
    receipt = out/"pilot-review.json"
    save(receipt,evidence)
    fingerprint = hashlib.sha256(receipt.read_bytes()).hexdigest()
    print("Pilot ready for review",fingerprint,flush=True)
    deadline = monotonic()+900
    release = out/"pilot-reviewed.sha256"
    while not release.exists() and monotonic()<deadline:
        sleep(5)
    if not release.exists() or release.read_text().strip()!=fingerprint:
        raise RuntimeError("Pilot was not released with the matching review digest")
    timed = {}
    results = {}
    order = ["direct_stock_d0","nvfp4_d0","int4_d1","direct_d0","fp8_d0","int8_d1",
             "direct_d1","int4_d0","nvfp4_d1","int8_d0","fp8_d1","bf16"]
    for name in order:
        arm = definitions[name]
        timed[name],results[name] = evaluate(arm,study,rows,out/"timed"/name)
        if arm.hier_mode=="hier":
            results[name].update(replay(arm,study,rows,out/"traced"/name,timed[name]))
        save(out/"progress.json",{"completed":list(results),"latest":name,"latest_result":results[name]})
    for name,arm in definitions.items():
        if arm.hier_mode=="hier":
            for base in ("direct_stock_d0",f"direct_d{int(arm.delta)}","bf16"):
                results[name].setdefault("comparisons",{})[base] = comparison(timed[base],timed[name])
    divergence = paper._run_divergence(args.study,args.manifest,timed,out)
    save(out/"summary.json",dict(gpu=gpu, manifest_sha256=STANDARD_SHA, counts=COUNTS,
                                 arms=results,divergence=divergence["summary"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("study","manifest","models","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    run(parser.parse_args())
