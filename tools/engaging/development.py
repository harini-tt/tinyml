"""Run matched calibration studies of output caps or an INT8 vocabulary projection."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run
from tools.engaging_bench import (
    MAN,
    check_records,
    configuration,
    digest,
    identity,
    monitor_gpu,
)
from tools.engaging_stats import comparison


def designs(study):
    if study == "length":
        jobs = []
        for i, cap in enumerate((128, 8, 512, 32)):
            methods = (
                ("dflash", "hier-exact") if i % 2 == 0 else ("hier-exact", "dflash")
            )
            jobs.extend(("base", method, cap) for method in methods)
        return jobs
    return [
        ("base", "replica-dflash", 0),
        ("variant", "replica-dflash", 0),
        ("variant", "hier-exact", 0),
        ("base", "hier-exact", 0),
        ("base", "hier-relaxed", 0),
        ("variant", "hier-relaxed", 0),
    ]


def trial_dir(out, settings):
    label, method, cap = settings
    return out / f"{label}-{method}-{cap or 'full'}"


def invoke(cmd, log):
    with log.open("x") as stream:
        subprocess.run(
            [sys.executable, "-m", *cmd],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )


def timed_case(replica, dest, method, cap, gpu):
    study, trial = configuration(method, "timing", replica, gpu, dest)
    study["sglang"]["extra_env"].pop("TINYML_HIER_TIMING", None)
    rows = read_jsonl(MAN / "calibration.jsonl")
    if cap:
        study["per_prompt_budget"] = True
        rows = [dict(p, max_new_tokens=cap) for p in rows]
    with monitor_gpu(dest / "gpu.csv"):
        result = run([trial], rows, study, "sglang", str(dest / "method"))
    if result != {"ok": len(rows), "error": 0, "unsupported": 0}:
        raise ValueError(f"Incomplete calibration result: {result}")
    records = read_jsonl(dest / "method/records.jsonl")
    check_records(records, [r["prompt_id"] for r in rows])
    if cap and any(r["generation_budget"] != cap for r in records):
        raise ValueError("A context limit changed one or more assigned output caps")


def summarize(study, tables):
    if study == "head":
        return {
            m: comparison(tables["base", m, 0], tables["variant", m, 0])
            for m in ("replica-dflash", "hier-exact", "hier-relaxed")
        }
    result = {}
    for cap in (8, 32, 128, 512):
        direct, hier = [tables["base", m, cap] for m in ("dflash", "hier-exact")]
        common = {r["prompt_id"] for r in direct if r["completion_tokens"] == cap} & {
            r["prompt_id"] for r in hier if r["completion_tokens"] == cap
        }
        group = {
            "all_requests": comparison(direct, hier),
            "both_reached_cap": len(common),
        }
        if common:
            group["both_reached_cap_only"] = comparison(
                [r for r in direct if r["prompt_id"] in common],
                [r for r in hier if r["prompt_id"] in common],
            )
        result[str(cap)] = group
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("length", "head"))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--variant", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", nargs=3, metavar=("LABEL", "METHOD", "CAP"))
    args = parser.parse_args()
    if bool(args.variant) != (args.study == "head"):
        parser.error("The head study requires a distinct variant checkpoint")
    out = args.out.resolve()
    replicas = {"base": args.base.resolve()}
    if args.variant:
        replicas["variant"] = args.variant.resolve()
    if args.worker:
        label, method, cap = args.worker
        case = (label, method, int(cap))
        if case not in designs(args.study):
            raise ValueError(f"Unknown development condition: {case}")
        proof = json.loads((out / label / "gpu-smoke-passed.json").read_text())[
            "identity"
        ]
        if proof["job"] != os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Wrong allocation")
        os.environ["TINYML_GPU_UUID"] = proof["uuid"]
        timed_case(
            replicas[label], trial_dir(out, case), method, int(cap), proof["gpu"]
        )
        return

    out.mkdir(parents=True)
    # Catch loader failures with six small requests before spending time on two full gates.
    if args.variant:
        variant_manifest = json.loads(
            (replicas["variant"] / "head_variant.json").read_text()
        )
        if variant_manifest["parent_sha256"] != digest(
            replicas["base"] / "model.safetensors"
        ):
            # Two output-head variants can share the same dense parent.
            sibling = json.loads((replicas["base"] / "head_variant.json").read_text())
            if (
                sibling["variant_sha256"]
                != digest(replicas["base"] / "model.safetensors")
                or sibling["parent_sha256"] != variant_manifest["parent_sha256"]
                or sibling["unchanged_tensor_sha256"]
                != variant_manifest["unchanged_tensor_sha256"]
                or len(sibling["unchanged_tensor_sha256"]) != 902
            ):
                raise ValueError(
                    "The two checkpoints do not share the same q276 decoder weights"
                )
        if variant_manifest["variant_sha256"] != digest(
            replicas["variant"] / "model.safetensors"
        ):
            raise ValueError("Variant checkpoint hash mismatch")
        loader = out / "loader"
        loader.mkdir()
        invoke(
            [
                "tools.engaging_bench",
                "one",
                "--method",
                "replica-dflash",
                "--stage",
                "smoke",
                "--replica",
                str(replicas["variant"]),
                "--out",
                str(loader),
                "--gpu",
                "loader smoke",
            ],
            out / "loader.log",
        )
        if variant_manifest["method"].startswith("NVFP4") and "NVFP4 vocabulary checked" not in (out / "loader.log").read_text():
            raise ValueError("The loaded NVFP4 vocabulary head did not pass its numerical check")
        from tools.engaging_bench import panel

        check_records(
            read_jsonl(loader / "replica-dflash/records.jsonl"),
            [p["prompt_id"] for p in panel("smoke")],
        )
    proofs = {}
    for label, replica in replicas.items():
        folder = out / label
        folder.mkdir()
        invoke(
            [
                "tools.engaging_bench",
                "smoke",
                "--replica",
                str(replica),
                "--out",
                str(folder),
            ],
            out / f"{label}-smoke.log",
        )
        proofs[label] = json.loads((folder / "gpu-smoke-passed.json").read_text())[
            "identity"
        ]
        if proofs[label] != identity(replica):
            raise ValueError("Device, source or checkpoint changed after smoke")
    order = designs(args.study)
    write_json(
        out / "design.json",
        dict(
            order=order,
            script_sha256=digest(Path(__file__)),
            ids=[p["prompt_id"] for p in read_jsonl(MAN / "calibration.jsonl")],
            jobs={label: p["job"] for label, p in proofs.items()},
        ),
    )
    tables = {}
    for case in order:
        label, method, cap = case
        dest = trial_dir(out, case)
        dest.mkdir()
        cmd = [
            "tools.engaging.development",
            args.study,
            "--base",
            str(replicas["base"]),
            "--out",
            str(out),
            "--worker",
            label,
            method,
            str(cap),
        ]
        if args.variant:
            cmd.extend(["--variant", str(replicas["variant"])])
        log = dest / "run.log"
        invoke(cmd, log)
        activated = any(
            " constructed over " in s and "(mode=hier)" in s
            for s in log.read_text().splitlines()
        )
        if activated != method.startswith("hier-"):
            raise ValueError("Unexpected plugin activation")
        tables[case] = read_jsonl(dest / "method/records.jsonl")
    write_json(out / "paired.json", summarize(args.study, tables))


if __name__ == "__main__":
    main()
