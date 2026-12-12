"""Compare single-token BF16 and both exact speculative workers under the same kernel settings."""

import argparse
import json
import os
from pathlib import Path

from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run
from sglang_engine.runtime import sglang_runtime
from tools.engaging.development import invoke
from tools.engaging_bench import check_records, configuration, digest, identity, monitor_gpu, oracle_check, panel
from tools.engaging_stats import comparison

ROLES = {"bf16": "target", "dflash": "target_drafted", "hier-exact": "inner"}
MODES = ("ordinary", "invariant")
ORDER = [(m, s) for i, m in enumerate(ROLES) for s in (MODES if i % 2 == 0 else MODES[::-1])]


def configure(method, mode, stage, replica, gpu, out):
    study, trial = configuration(method, stage, replica, gpu, out)
    options = study["sglang"]
    for key in ("TINYML_HIER_TRACE", "TINYML_HIER_MARGIN", "TINYML_HIER_TIMING"):
        options["extra_env"].pop(key, None)
    flags = options["extra_args"].setdefault(ROLES[method], [])
    flags.extend(["--disable-radix-cache", "--attention-backend", "flashinfer"])
    if mode == "invariant":
        flags.append("--enable-deterministic-inference")
    return study, trial


def verify(rows, method, mode, stage):
    check_records(rows, [p["prompt_id"] for p in panel(stage)])
    for r in rows:
        server = r["backend"]["servers"][ROLES[method]]
        cfg = server["resolved"]
        if cfg["enable_deterministic_inference"] != (mode == "invariant") or not cfg["disable_radix_cache"]:
            raise ValueError("Effective kernel or cache flags differ")
        if cfg["attention_backend"] != "flashinfer" or cfg["kv_cache_dtype"] != "bf16":
            raise ValueError("Changed attention backend or KV precision")


def analyze(tables):
    result = {}
    for m, s in ORDER:
        candidate = tables[s+"-"+m]
        refs = {"own-bf16": s+"-bf16", "ordinary-bf16": "ordinary-bf16"}
        if m == "hier-exact":
            refs["same-kernel-direct"] = s+"-dflash"
        if s == "invariant":
            refs["ordinary-same-method"] = "ordinary-"+m
        measures = {}
        for label, name in refs.items():
            ref = tables[name]
            if [r["prompt_id"] for r in ref] != [r["prompt_id"] for r in candidate]:
                raise ValueError("Unaligned deterministic controls")
            match = [a["token_ids"] == b["token_ids"] for a,b in zip(ref, candidate, strict=True)]
            measures[label] = dict(identical_sequences=sum(match), total=len(match), paired=comparison(ref, candidate))
        result[s+"-"+m] = measures
    return result


def promote(summary):
    baseline = summary["ordinary-hier-exact"]["own-bf16"]
    candidate = summary["invariant-hier-exact"]["own-bf16"]
    if baseline["total"] != 32 or candidate["total"] != 32:
        raise ValueError("Expected the prespecified development cohort")
    ordinary, invariant = baseline["identical_sequences"], candidate["identical_sequences"]
    return invariant >= ordinary+3 or invariant == 32 and ordinary < 32


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replica", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--worker", nargs=3, metavar=("METHOD","MODE","STAGE"))
    p.add_argument("--grade", type=Path)
    args = p.parse_args()
    out = args.out.resolve()
    if args.grade:
        from tools.engaging_grade import publish_grades

        dev = json.loads((out/"kernel-development.json").read_text())
        if not dev["advance"]:
            return
        timing = json.loads((out/"kernel-panel.json").read_text())
        files = {s+"-"+m: out/"kernel-evaluation"/(s+"-"+m)/"method/records.jsonl" for m,s in ORDER}
        def graded_comparison(tables):
            measured = analyze(tables)
            for m, stats in timing.items():
                for label, comp in stats.items():
                    if measured[m][label]["identical_sequences"] != comp["identical_sequences"] or any(
                        measured[m][label]["paired"][g]["completion_time_speedup"] != v["completion_time_speedup"]
                        for g,v in comp["paired"].items()
                    ):
                        raise ValueError("Grading changed sequence agreement or timing")
            return measured
        publish_grades(args.grade, out, "evaluation", files, graded_comparison)
        return
    if args.worker:
        m,s,stage = args.worker
        if m not in ROLES or s not in MODES or stage not in ("smoke","timing","evaluation"):
            raise ValueError("Unknown kernel comparison arm")
        gate = json.loads((out/"gpu-smoke-passed.json").read_text())["identity"]
        if gate["job"] != os.environ["SLURM_JOB_ID"]:
            raise ValueError("Changed allocation")
        os.environ["TINYML_GPU_UUID"] = gate["uuid"]
        folder = out/("kernel-"+stage)/(s+"-"+m)
        study,trial = configure(m,s,stage,args.replica,gate["gpu"],folder)
        prompts = panel(stage)
        with monitor_gpu(folder/"gpu.csv"):
            status = run([trial],prompts,study,"sglang",str(folder/"method"))
        if status != {"ok":len(prompts),"error":0,"unsupported":0}:
            raise ValueError(status)
        verify(read_jsonl(folder/"method/records.jsonl"),m,s,stage)
        return
    out.mkdir(parents=True)
    invoke(["tools.engaging_bench","smoke","--replica",str(args.replica),"--out",str(out)],out/"decoder.log")
    gate = json.loads((out/"gpu-smoke-passed.json").read_text())["identity"]
    if identity(args.replica) != gate:
        raise ValueError("Changed benchmark source or device")
    write_json(out/"design.json", dict(job=gate["job"],device=gate["gpu"],sha256=digest(Path(__file__)),
        attention="flashinfer",radix=False,order=ORDER,
        selection="advance if hierarchy recovers at least 3/32 extra entire sequences or reaches 32/32 from below"))
    def measure(stage):
        tables = {}
        for m,s in ORDER:
            name = s+"-"+m
            dest = out/("kernel-"+stage)/name
            dest.mkdir(parents=True)
            invoke(["tools.engaging.batch_invariance","--replica",str(args.replica),"--out",str(out),
                    "--worker",m,s,stage],dest/"launch.log")
            tables[name] = read_jsonl(dest/"method/records.jsonl")
        return tables

    guards = measure("smoke")
    checks = {}
    for s in MODES:
        study,trial = configure("bf16",s,"smoke",args.replica,gate["gpu"],out)
        oracle = sglang_runtime(trial.experiment,study)
        try:
            checks[s] = oracle_check({m:guards[s+"-"+m] for m in ROLES},oracle,{r["prompt_id"]:r for r in panel("smoke")})
        finally:
            oracle.close()
    write_json(out/"kernel-smoke.json", checks)
    dev = analyze(measure("timing"))
    advance = promote(dev)
    write_json(out/"kernel-development.json", dict(results=dev,advance=advance))
    if advance:
        write_json(out/"kernel-panel.json",analyze(measure("evaluation")))


if __name__ == "__main__":
    main()
