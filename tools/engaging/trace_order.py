"""Separate prompt-order effects from diagnostic instrumentation at exact verifier disagreements."""

import argparse
import json
import os
from pathlib import Path
from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run, validate_manifest
from tools.engaging.development import invoke
from tools.engaging.flag_trace import flagged_prompts, locate
from tools.engaging_bench import check_records, check_trace, configuration, digest, identity, panel

ORDER = ("full-fast", "subset-traced", "subset-fast", "full-traced")
METHOD = "hier-exact"


def setup(base, arm, out, gpu, flags):
    sample, probe = arm.split("-")
    where = out / arm
    study, trial = configuration(METHOD, "evaluation", base, gpu, where)
    changes = study["sglang"]["extra_env"]
    if probe != "fast":
        changes["TINYML_HIER_TRACE"] = str(where / "cycles.jsonl")
    if probe == "traced":
        changes["TINYML_HIER_MARGIN"] = "0"
    rows = panel("evaluation")
    if sample == "subset":
        rows = flagged_prompts(study, rows, {e["prompt_id"] for e in flags})
    validate_manifest(rows, trial.phase, study)
    return study, trial, rows


def evaluate_arm(out, arm, flags, original):
    sample, instrument = arm.split("-")
    root = out / arm
    rows = read_jsonl(root / "method/records.jsonl")
    expected = [p["prompt_id"] for p in panel("evaluation")]
    if sample == "subset":
        selected = {e["prompt_id"] for e in flags}
        expected = [pid for pid in expected if pid in selected]
    check_records(rows, expected)
    if [r["prompt_id"] for r in rows] != expected:
        raise ValueError("Request order changed")
    logs = root / "cycles.jsonl"
    if logs.exists() != (instrument != "fast"):
        raise ValueError("Unexpected instrumentation")
    trace = read_jsonl(logs) if logs.exists() else []
    proof = check_trace(rows, trace, 48) if trace else None
    per_id = {r["prompt_id"]: r for r in rows}
    events = []
    for e in flags:
        pid, i = e["prompt_id"], e["position"]
        old, new = original[pid], per_id[pid]
        a, b = old["token_ids"], new["token_ids"]
        same = len(b)>i and a[:i]==b[:i]
        item = dict(prompt_id=pid, position=i, same_history=same, original=a[i],
                    whole_sequence_identical=a==b, token=b[i] if same else None,
                    cached_tokens=new["prompt_tokens"]-new["counters"]["inner_recomputed_positions"])
        if trace:
            cycles = [c for c in trace if c["request"] == new["request_ids"][0]]
            item["decision"] = locate(new, cycles, e, a)
        events.append(item)
    return dict(events=events, proof=proof, raw_sha256=digest(root/"method/records.jsonl"),
                trace_sha256=digest(logs) if trace else None,
                whole_outputs_equal_to_original=sum(r["token_ids"]==original[r["prompt_id"]]["token_ids"] for r in rows),
                prompts=len(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("replica","original","adjudication","out"):
        p.add_argument("--"+field, required=True, type=Path)
    p.add_argument("--arm", choices=(*ORDER, "full-traceonly", "subset-traceonly"))
    args = p.parse_args()
    out = args.out.resolve()
    doc = json.loads(args.adjudication.read_text())
    flags = [e for e in doc["events"] if e["method"]==METHOD]
    source = args.original / METHOD / "records.jsonl"
    if doc["input_sha256"][METHOD]!=digest(source) or not flags:
        raise ValueError("Flagged source does not match")
    original = {r["prompt_id"]:r for r in read_jsonl(source)}
    if args.arm:
        proof = json.loads((out/"gpu-smoke-passed.json").read_text())["identity"]
        if proof["job"]!=os.environ["SLURM_JOB_ID"]:
            raise ValueError("Wrong GPU allocation")
        os.environ["TINYML_GPU_UUID"] = proof["uuid"]
        study, trial, rows = setup(args.replica, args.arm, out, proof["gpu"], flags)
        counts = run([trial], rows, study, "sglang", str(out/args.arm/"method"))
        if counts!={"ok":len(rows),"error":0,"unsupported":0}:
            raise ValueError(counts)
        return
    out.mkdir(parents=True)
    for arm in ORDER:
        setup(args.replica, arm, out, doc["device"], flags)
    invoke(["tools.engaging_bench","smoke","--replica",str(args.replica),"--out",str(out)],out/"gate.log")
    now = identity(args.replica)
    previous = json.loads((args.original/"identity.json").read_text())
    if now!=json.loads((out/"gpu-smoke-passed.json").read_text())["identity"] or any(
        now[k]!=previous[k] for k in ("gpu","source","model_revisions","replica","panels","cuda","torch")
    ):
        raise ValueError("Experiment differs from the original benchmark")
    write_json(out/"design.json",dict(arms=ORDER, adjudication_sha256=digest(args.adjudication),
                original_job=previous["job"], method=METHOD, source_sha256=digest(source),
                conditional="If full versus instrumented changes any token sequence at the same prompt order, run a trace without the replica margin diagnostic for that order.",
                script_sha256=digest(Path(__file__))))
    reports = {}
    def measure(arm):
        (out/arm).mkdir()
        invoke(["tools.engaging.trace_order","--replica",str(args.replica),"--out",str(out),
                "--original",str(args.original),"--adjudication",str(args.adjudication),"--arm",arm],
               out/arm/"run.log")
        reports[arm] = evaluate_arm(out, arm, flags, original)
    for arm in ORDER:
        measure(arm)
    for sample in ("full", "subset"):
        fast, traced = [read_jsonl(out/(sample+"-"+tag)/"method/records.jsonl") for tag in ("fast","traced")]
        if any(a["token_ids"]!=b["token_ids"] for a,b in zip(fast,traced,strict=True)):
            measure(sample+"-traceonly")
    write_json(out/"trace-order.json", reports)


if __name__=="__main__":
    main()
