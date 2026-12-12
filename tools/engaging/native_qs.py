"""Tune the native stock quantized autoregressive drafter on development, then compare on held-out prompts."""

import argparse
import json
import os
from pathlib import Path

from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run
from sglang_engine.runtime import sglang_runtime
from tools.engaging.development import invoke
from tools.engaging_bench import (
    check_records,
    configuration,
    digest,
    identity,
    monitor_gpu,
    oracle_check,
    panel,
)
from tools.engaging_stats import comparison

GAMMAS = (2, 4, 8, 16)


def qs_args(replica, gamma):
    return [
        "--speculative-algorithm",
        "STANDALONE",
        "--speculative-draft-model-path",
        str(replica),
        "--speculative-draft-model-quantization",
        "compressed-tensors",
        "--fp4-gemm-backend",
        "marlin",
        "--speculative-num-steps",
        str(gamma),
        "--speculative-eagle-topk",
        "1",
        "--speculative-num-draft-tokens",
        str(gamma + 1),
    ]


def work(method, stage, replica, out, gpu):
    qs = method.startswith("qs-")
    name = "bf16" if qs else method
    study, trial = configuration(
        name,
        "smoke" if stage == "smoke" else "timing" if stage == "development" else "evaluation",
        replica,
        gpu,
        out,
    )
    study["sglang"]["extra_env"].pop("TINYML_HIER_TIMING", None)
    if qs:
        gamma = int(method.split("-")[1])
        if gamma not in GAMMAS:
            raise ValueError(gamma)
        study["sglang"]["extra_args"]["target"].extend(qs_args(replica, gamma))
    prompts = panel("timing" if stage == "development" else stage)
    with monitor_gpu(out / "gpu.csv"):
        counts = run([trial], prompts, study, "sglang", str(out / "method"))
    if counts != {"ok": len(prompts), "error": 0, "unsupported": 0}:
        raise ValueError(f"Failed {method}/{stage}: {counts}")
    rows = read_jsonl(out / "method/records.jsonl")
    check_records(rows, [r["prompt_id"] for r in prompts])
    if qs and not any(r["counters"].get("bf16_verification_proposed", 0) > 0 for r in rows):
        raise ValueError("The stock server returned no draft proposals")
    return rows


def pick(costs):
    shortest = min(costs.values())
    return min(g for g, t in costs.items() if t <= 1.01 * shortest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replica", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worker", nargs=2, metavar=("METHOD", "STAGE"))
    args = p.parse_args()
    out, replica = args.out.resolve(), args.replica.resolve()
    if args.worker:
        method, stage = args.worker
        proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
        if proof["job"] != os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Wrong worker allocation")
        os.environ["TINYML_GPU_UUID"] = proof["uuid"]
        work(method, stage, replica, out / stage / method, proof["gpu"])
        return
    out.mkdir(parents=True)
    invoke(
        ["tools.engaging_bench", "smoke", "--replica", str(replica), "--out", str(out)],
        out / "decoder-smoke.log",
    )
    proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
    if proof != identity(replica):
        raise ValueError("Allocation changed after the decoder smoke")
    write_json(
        out / "design.json",
        dict(
            gammas=GAMMAS,
            selection="smallest gamma within 1% of minimum summed time on 32 development prompts",
            quantized_kv_cache=False,
            script_sha256=digest(Path(__file__)),
        ),
    )

    def collect(method, stage):
        d = out / stage / method
        d.mkdir(parents=True)
        invoke(
            [
                "tools.engaging.native_qs",
                "--out",
                str(out),
                "--replica",
                str(replica),
                "--worker",
                method,
                stage,
            ],
            d / "run.log",
        )
        rows = read_jsonl(d / "method/records.jsonl")
        active = any(
            " constructed over " in s and "(mode=hier)" in s
            for s in (d / "run.log").read_text().splitlines()
        )
        if active != (method == "hier-exact"):
            raise ValueError("Unexpected hierarchy plugin state")
        return rows

    small = {}
    for gamma in GAMMAS:
        # Keep the native study's six-prompt smoke distinct from the top-level decoder gate directory.
        method = f"qs-{gamma}"
        small[gamma] = collect(method, "smoke")
    baseline, trial = configuration("bf16", "smoke", replica, proof["gpu"], out)
    oracle = sglang_runtime(trial.experiment, baseline)
    try:
        prompts = {r["prompt_id"]: r for r in panel("smoke")}
        checks = {
            g: oracle_check({"dflash": rows}, oracle, prompts)["dflash"] for g, rows in small.items()
        }
    finally:
        oracle.close()
    write_json(out / "native-smoke-passed.json", checks)
    dev = {g: collect(f"qs-{g}", "development") for g in (8, 2, 16, 4)}
    costs = {g: sum(r["latency_s"] for r in rows) for g, rows in dev.items()}
    gamma = pick(costs)
    write_json(out / "choice.json", dict(development_seconds=costs, chosen_gamma=gamma))
    candidate = f"qs-{gamma}"
    panels = {m: collect(m, "evaluation") for m in ("dflash", candidate, "hier-exact", "bf16")}
    pairs = {
        f"{a}_vs_{b}": comparison(panels[b], panels[a])
        for a, b in (
            (candidate, "bf16"),
            ("hier-exact", candidate),
            ("dflash", candidate),
            ("hier-exact", "dflash"),
        )
    }
    write_json(out / "paired.json", dict(chosen_gamma=gamma, results=pairs))


if __name__ == "__main__":
    main()
