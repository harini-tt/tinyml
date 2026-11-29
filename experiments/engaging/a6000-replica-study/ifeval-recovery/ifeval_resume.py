"""Finish the missing IFEval prompts on a fresh RTX A6000 using the original native worker.

Run from the original source checkout. Resumed output is for paired quality scoring.
Each COMPLETED native response retains its original prompt-manifest and job provenance.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PINNED_PANEL = "f077097f5630af12fb8c7f4966c4590db6fc3526dca256fb8abf3512b869c7af"


def load(path):
    return json.loads(path.read_bytes())


def rows_written(path):
    if not path.is_file():
        return []
    payload = path.read_bytes()
    if payload and not payload.endswith(b"\n"):
        payload = payload.rpartition(b"\n")[0]
    return [json.loads(line) for line in payload.splitlines()]


def manifest_sha(tasks):
    return hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest()


def inspect_arm(directory, tasks, native, *, completed=False):
    rows = rows_written(directory / "records.jsonl")
    ids = [r["prompt_id"] for r in rows]
    if ids != [r["prompt_id"] for r in tasks[:len(rows)]]:
        raise ValueError(f"Unexpected prompt order in {directory}")
    if rows:
        native.check_records(rows, ids)
        expected = manifest_sha(tasks)
        if any(r["manifest_sha256"] != expected for r in rows):
            raise ValueError(f"Prompt text changed in {directory}")
    summary = directory / "summary.json"
    if completed or summary.exists():
        if len(rows) != len(tasks) or load(summary) != {"ok": len(tasks), "error": 0, "unsupported": 0}:
            raise ValueError(f"Invalid closed arm in {directory}")
    return rows


def original_plan(prior, native):
    tasks = native.tasks("ifeval")
    arms = native.arms("ifeval")
    names = [arm.name for arm in arms]
    design = load(prior / "design.json")
    if (len(tasks) != 541 or design["script"] != PINNED_PANEL
            or [r["prompt_id"] for r in tasks] != design["prompt_ids"]
            or [a["name"] for a in design["arms"]] != names
            or set(load(prior / "arm-smoke.json")) != set(names)):
        raise ValueError("Original IFEval design or smoke does not match the registered study")
    plan = {}
    for name in names:
        directory = prior / "timed" / name / "method"
        rows = inspect_arm(directory, tasks, native)
        plan[name] = {
            "original_rows": len(rows),
            "prefix_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
            "missing_ids": [t["prompt_id"] for t in tasks[len(rows):]],
        }
    return tasks, arms, plan


def run(state, replica, prior, out):
    from tools.engaging import team_panel as native

    identity = load(prior / "gpu-smoke-passed.json")["identity"]
    if native.digest(Path(native.__file__)) != PINNED_PANEL or identity["gpu"] != "NVIDIA RTX A6000":
        raise ValueError("Recovery requires the original native panel and a genuine RTX A6000 run")
    tasks, arms, plan = original_plan(prior, native)
    pending = [a for a in arms if plan[a.name]["missing_ids"]]
    out.mkdir(parents=True)
    native.write_json(out / "recovery-plan.json", dict(original_job=identity["job"], arms=plan))
    if not pending:
        native.write_json(out / "quality-recovery.json", {"all_arms_previously_complete": True})
        return
    native.invoke(["tools.engaging_bench", "smoke", "--out", str(out), "--replica", str(replica)], out/"base-smoke.log")
    proof = load(out / "gpu-smoke-passed.json")["identity"]
    if proof != native.identity(replica) or proof["job"] != os.environ["SLURM_JOB_ID"]:
        raise ValueError("Fresh smoke belongs to a different allocation")
    keys = ("gpu", "driver", "model_revisions", "replica", "source", "panels", "cuda", "torch", "sglang",
            "sglang_source", "checkpoint_provenance")
    if (native.MODEL != "qwen3_8b" or proof["calibration_label"] != "verified-q276"
            or any(identity[k] != proof[k] for k in keys)):
        raise ValueError("Recovery hardware, engine, model registration or environment differs from prior run")
    args = SimpleNamespace(suite="ifeval", state=state, replica=replica, out=out)
    guards = {a.name: native.run_arm(a, args, "guard") for a in pending}
    study, trial, smoke_tasks = native.setup(arms[0], "ifeval", state, replica, proof["gpu"], "guard", out)
    oracle = native.sglang_runtime(trial.experiment, study)
    try:
        replay = native.oracle_check(guards, oracle, {r["prompt_id"]: r for r in smoke_tasks},
                                     policy_deltas={a.name: a.delta for a in pending})
    finally:
        oracle.close()
    for a in pending:
        if a.hierarchical:
            cycles = native.read_jsonl(out / "guard" / a.name / "cycles.jsonl")
            replay[a.name]["trace"] = native.summarize(guards[a.name], cycles, a.width)["proof"]
    native.write_json(out / "arm-smoke.json", replay)
    original_invoke = native.invoke

    def invoke_suffix(cmd, log):
        if cmd[0] != "tools.engaging.team_panel" or cmd[-1] != "timed":
            raise ValueError("Unexpected supplemental worker")
        original_invoke(["ifeval_resume", *cmd[1:]], log)

    with patch.object(native, "invoke", invoke_suffix):
        for a in pending:
            native.run_arm(a, args, "timed")
            inspect_arm(out / "timed" / a.name / "method", tasks[plan[a.name]["original_rows"]:], native,
                        completed=True)
    native.write_json(out / "quality-recovery.json", {
        "original_job": identity["job"], "recovery_job": proof["job"],
        "recovered_rows": {a.name: len(plan[a.name]["missing_ids"]) for a in pending},
        "panel_script_sha256": native.digest(Path(native.__file__)),
        "recovery_script_sha256": native.digest(Path(__file__)),
    })


def worker(args, arm):
    from tools.engaging import team_panel as native

    original_tasks = native.tasks("ifeval")
    plan = load(args.out/"recovery-plan.json")["arms"][arm.name]
    suffix = original_tasks[plan["original_rows"]:]
    if plan["missing_ids"] != [r["prompt_id"] for r in suffix] or not suffix:
        raise ValueError("Recovery prompt manifest changed")
    with patch.object(native, "tasks", return_value=suffix):
        native.worker(arm, args, "timed")


if __name__ == "__main__":
    from tools.engaging import team_panel as native
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["ifeval"])
    for key in ("state", "replica", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--worker", nargs=2)
    args = p.parse_args()
    if args.worker:
        name, phase = args.worker
        if phase != "timed":
            raise ValueError(phase)
        worker(args, next(a for a in native.arms(args.suite) if a.name == name))
    elif args.prior is not None:
        run(args.state, args.replica, args.prior, args.out)
    else:
        p.error("--prior is required for recovery")
