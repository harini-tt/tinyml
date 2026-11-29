"""Measure the code-quality and latency frontier at fixed verifier width on the original panel."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from data import read_jsonl, write_json
from run import run
from sglang_engine.runtime import sglang_runtime
from tools.engaging.development import invoke
from tools.engaging_bench import METHODS, check_records, configuration, digest, identity, monitor_gpu, qualify_arms, panel
from tools.engaging_stats import comparison

# Interleave the two engines and endpoints. This order is fixed before the sweep.
CASES = {
    "direct-d0": ("dflash", 0., 16),
    "hier-d05": ("hier-relaxed", .5, 64),
    "direct-d025": ("dflash-relaxed", .25, 16),
    "hier-d1": ("hier-relaxed", 1., 64),
    "direct-d1": ("dflash-relaxed", 1., 16),
    "hier-d0": ("hier-exact", 0., 64),
    "direct-d05": ("dflash-relaxed", .5, 16),
    "hier-d025": ("hier-relaxed", .25, 64),
    "hier-d0-k48": ("hier-exact", 0., 48),
}
PAIRS = [(f"direct-d{d}", f"hier-d{d}") for d in ("0", "025", "05", "1")]
PAIRS += [(f"{m}-d0", f"{m}-d{d}") for m in ("hier", "direct") for d in ("025", "05", "1")]
PAIRS += [("hier-d0-k48", "hier-d0")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--worker", nargs=2, metavar=("CASE", "STAGE"))
    args = parser.parse_args()
    out, rep = args.out.resolve(), args.replica.resolve()
    if args.worker:
        name, stage = args.worker
        parent = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
        if os.environ.get("SLURM_JOB_ID") != parent["job"]:
            raise ValueError("Expected the gated allocation")
        os.environ["TINYML_GPU_UUID"] = parent["uuid"]
        method, delta, width = CASES[name]
        dest = out / stage / name
        study, trial = configuration(method, "smoke-fast" if stage == "guard" else stage, rep, parent["gpu"], dest)
        study["sglang"]["extra_env"].update(TINYML_HIER_DELTA=str(delta), TINYML_HIER_BUFFER=str(width))
        trial = replace(trial, schedule=replace(trial.schedule, buffer_cap=width))
        tasks = panel("smoke" if stage == "guard" else stage)
        with monitor_gpu(dest / "gpu.csv"):
            counts = run([trial], tasks, study, "sglang", str(dest / "method"))
        if counts != {"ok": len(tasks), "unsupported": 0, "error": 0}:
            raise ValueError(counts)
        return
    out.mkdir(parents=True)
    invoke(["tools.engaging_bench", "smoke", "--out", str(out), "--replica", str(rep)], out / "decoder.log")
    proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
    if proof != identity(rep):
        raise ValueError("Allocation changed")
    write_json(out / "design.json", dict(cases=CASES, pairs=PAIRS, order=list(CASES), script_sha256=digest(Path(__file__)),
                                         panel="evaluation", interpretation="exploratory original-panel fixed-width frontier"))
    def measure(name, stage):
        dest = out / stage / name
        dest.mkdir(parents=True)
        log = dest / "run.log"
        invoke(["tools.engaging.relaxation_curve", "--out", str(out), "--replica", str(rep), "--worker", name, stage], log)
        records = read_jsonl(dest / "method/records.jsonl")
        check_records(records, [p["prompt_id"] for p in panel("smoke" if stage == "guard" else stage)])
        mode = METHODS[CASES[name][0]][1]
        found = [s for s in log.read_text().splitlines() if "tinyml_sglang:" in s and " constructed over " in s]
        if (mode == "off" and found) or (mode != "off" and not any(f"(mode={mode})" in s for s in found)):
            raise ValueError(f"Unexpected worker for {name}")
        return records
    controls = {name: measure(name, "guard") for name in reversed(CASES)}
    study, trial = configuration("bf16", "smoke", rep, proof["gpu"], out)
    oracle = sglang_runtime(trial.experiment, study)
    try:
        replay = qualify_arms(controls, oracle, {r["prompt_id"]: r for r in panel("smoke")},
                              policy_deltas={name: info[1] for name, info in CASES.items()},
                              dest=out, required=("direct-d0",))
    finally:
        oracle.close()
    write_json(out / "threshold-smoke.json", replay)
    rows = {case: measure(case, "evaluation") for case in CASES if case in replay}
    write_json(out / "paired.json", {f"{a}_vs_{b}": comparison(rows[b], rows[a])
                                     for b, a in PAIRS if a in rows and b in rows})


if __name__ == "__main__":
    main()
