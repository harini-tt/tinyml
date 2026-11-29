"""Assemble a disjoint set of native IFEval responses for official quality scoring."""
import argparse
import json
from pathlib import Path
from ifeval_resume import inspect_arm, load, original_plan
from tools.engaging import team_panel as native


def join(prior, supplement, dest):
    tasks, arms, expected = original_plan(prior, native)
    plan = load(supplement/"recovery-plan.json")
    report = load(supplement/"quality-recovery.json")
    if plan["arms"] != expected or report["original_job"] != plan["original_job"]:
        raise ValueError("The original records changed after the continuation was planned")
    identity = load(prior/"gpu-smoke-passed.json")["identity"]
    followup = load(supplement/"gpu-smoke-passed.json")["identity"]
    if report["recovery_job"] != followup["job"] or plan["original_job"] != identity["job"]:
        raise ValueError("Wrong continuation allocations")
    if {a for a,p in expected.items() if p["missing_ids"]} != set(load(supplement/"arm-smoke.json")):
        raise ValueError("Every continued arm must have a fresh numerical guard")
    provenance = {}
    baseline = None
    for arm in arms:
        n = arm.name
        first = prior/"timed"/n/"method"
        later = supplement/"timed"/n/"method"
        left = inspect_arm(first, tasks, native)
        nleft = expected[n]["original_rows"]
        right = inspect_arm(later, tasks[nleft:], native, completed=True) if nleft < len(tasks) else []
        if len(right) != report["recovered_rows"].get(n, 0):
            raise ValueError("The completion receipt differs from the native records")
        together = left + right
        ids = [t["prompt_id"] for t in tasks]
        native.check_records(together, ids)
        if [r["prompt_id"] for r in together] != ids:
            raise ValueError("Merged records do not match the original prompt order")
        policy = set()
        for row in together:
            cfg = row["backend"]["configured_plugin"]
            kernels = row["backend"]["kernels"]
            policy.add((cfg["TINYML_HIER_MODE"], float(cfg["TINYML_HIER_DELTA"]),
                        int(cfg["TINYML_HIER_BUFFER"]), kernels["target"]["precision"],
                        kernels.get("replica", {}).get("precision"), kernels.get("head", {}).get("precision"),
                        row["backend"]["activation_dtype"], tuple(sorted(row["backend"]["cache_dtype"].items()))))
        if len(policy) != 1:
            raise ValueError(f"Native verifier configuration changed within {n}")
        mode, delta, width, target, middle, head, _activation, _cache = policy.pop()
        if (mode,delta,width,target) != (native.METHODS[arm.method][1],arm.delta,arm.width,"bf16"):
            raise ValueError(f"Native policy does not match the planned arm {n}")
        if (middle != (arm.precision if arm.hierarchical else None)
                or head != (None if arm.method == "bf16" else "bf16")):
            raise ValueError(f"Wrong middle or draft weights for {n}")
        limits = [[r[k] for k in ("prompt_id","prompt_tokens","generation_budget","max_seq_len")] for r in together]
        if baseline is None:
            baseline = limits
        elif limits != baseline:
            raise ValueError(f"Different prompt lengths or budgets in {n}")
        path = dest/n/"method"/"records.jsonl"
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text("".join(json.dumps(r)+"\n" for r in together))
        provenance[n] = [
            {"job": j, "prompts": len(rows), "native_file_sha256": native.digest(p/"records.jsonl")}
            for j,p,rows in [(identity["job"],first,left),(followup["job"],later,right)] if rows
        ]
    native.write_json(dest/"provenance.json", dict(arms=provenance, gpu=identity["gpu"], model="qwen3_8b",
                      note="Same locked prompt inputs, model and decoding policy. Grades combine native records. Timing ratios across allocations are excluded."))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("original","supplement","dest"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    join(a.original,a.supplement,a.dest)
