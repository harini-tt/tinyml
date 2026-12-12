"""Compare fixed width, margin, and cumulative risk on the development prompts after GPU smoke."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run
from sglang_engine.runtime import sglang_runtime
from tools.engaging_bench import MAN, check_records, check_trace, configuration, identity, oracle_check, panel
from tools.engaging_stats import comparison

POLICIES = {
    "fixed48": {},
    "fixed64": {"TINYML_HIER_BUFFER": "64"},
    "single-margin": {"TINYML_HIER_MARGIN": "0.5"},
    "cumulative-risk": {"TINYML_HIER_MARGIN": "0.5", "TINYML_HIER_RISK_CAP": "1",
                        "TINYML_HIER_RISK_MIN_TOKENS": "16"},
}


def work(policy, stage, replica, run_dir, gpu):
    dest = run_dir / "pilot" / policy
    study, trial = configuration("hier-exact", "smoke" if stage == "trace" else "smoke-fast",
                                 replica, gpu, dest)
    env = study["sglang"]["extra_env"]
    env.update(POLICIES[policy])
    if stage == "trace":
        env["TINYML_HIER_TRACE"] = str(dest / "trace.jsonl")
    rows = panel("smoke") if stage != "timed" else read_jsonl(MAN / "calibration.jsonl")
    if stage == "timed":
        study.update(max_new_tokens=1024, per_prompt_budget=False)
    counts = run([trial], rows, study, "sglang", str(dest / stage))
    if counts != {"ok":len(rows), "error":0, "unsupported":0}:
        raise ValueError(f"{policy}/{stage} failed: {counts}")
    records = read_jsonl(dest / stage / "records.jsonl")
    check_records(records, [r["prompt_id"] for r in rows])
    if stage == "trace":
        traces = check_trace(records, read_jsonl(dest / "trace.jsonl"), int(env["TINYML_HIER_BUFFER"]))
        if not traces["checks"]:
            raise ValueError("Policy smoke did not verify any tokens")
        write_json(dest / "trace-summary.json", traces)
    if stage != "timed":
        baseline, plain = configuration("bf16", "smoke", replica, gpu, dest)
        runtime = sglang_runtime(plain.experiment, baseline)
        try:
            proof = oracle_check({"hier-exact": records}, runtime, {r["prompt_id"]:r for r in rows})
        finally:
            runtime.close()
        write_json(dest / f"{stage}-replay.json", proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replica", type=Path, required=True)
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--stage", choices=["trace","fast","timed"])
    args = parser.parse_args()
    out, replica = args.out.resolve(), args.replica.resolve()
    marker = json.loads((out / "gpu-smoke-passed.json").read_text())
    if args.policy and args.stage:
        # Each child inherits the parent's allocation and its validated GPU UUID.
        if marker["identity"]["job"] != os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("Wrong Slurm allocation")
        work(args.policy, args.stage, replica, out, marker["identity"]["gpu"])
        return
    if marker["identity"] != identity(replica):
        raise RuntimeError("Policy comparison needs the matched allocation smoke")
    dest = out / "pilot"
    dest.mkdir()
    order = list(POLICIES)
    for policy in order:
        (dest / policy).mkdir()
    for stage in ("trace","fast","timed"):
        for policy in (order if stage != "timed" else list(reversed(order))):
            path = dest / policy / f"{stage}.log"
            with path.open("x") as log:
                subprocess.run([sys.executable,"-m","tools.engaging_pilot","--out",str(out),
                                "--replica",str(replica),"--policy",policy,"--stage",stage],
                               check=True, stdout=log, stderr=subprocess.STDOUT)
            if not any(" constructed over " in line and "(mode=hier)" in line for line in path.read_text().splitlines()):
                raise ValueError(f"Missing hierarchy activation in {path}")
    baseline = read_jsonl(dest / order[0] / "timed/records.jsonl")
    write_json(dest / "paired.json", {name:comparison(baseline,read_jsonl(dest / name / "timed/records.jsonl"))
                                      for name in order[1:]})


if __name__ == "__main__":
    main()
