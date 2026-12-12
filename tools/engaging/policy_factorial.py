"""Confirm cumulative-risk verification with both replica head precisions on the fresh panel."""

import argparse
import json
import os
from pathlib import Path

from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run
from tools.engaging.development import invoke
from tools.engaging_bench import check_records, configuration, digest, identity, monitor_gpu, panel
from tools.engaging_pilot import POLICIES
from tools.engaging_stats import comparison

CASES = ("base-fixed", "w8-risk", "direct", "w8-fixed", "base-risk")
PAIRS = [
    ("base-fixed", "base-risk"),
    ("w8-fixed", "w8-risk"),
    ("base-fixed", "w8-fixed"),
    ("base-risk", "w8-risk"),
    ("base-fixed", "w8-risk"),
    ("direct", "w8-risk"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--variant", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    out = args.out.resolve()
    paths = {"base": args.base.resolve(), "w8": args.variant.resolve()}
    if args.case:
        name = args.case
        label = "w8" if name.startswith("w8-") else "base"
        proof = json.loads((out / label / "gpu-smoke-passed.json").read_text())["identity"]
        if proof["job"] != os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Unexpected allocation")
        os.environ["TINYML_GPU_UUID"] = proof["uuid"]
        method = "dflash" if name == "direct" else "hier-exact"
        dest = out / "confirmation" / name
        study, trial = configuration(method, "confirmation", paths[label], proof["gpu"], dest)
        if name.endswith("-risk"):
            study["sglang"]["extra_env"].update(POLICIES["cumulative-risk"])
        tasks = panel("confirmation")
        with monitor_gpu(dest / "gpu.csv"):
            counts = run([trial], tasks, study, "sglang", str(dest / "method"))
        if counts != {"ok": len(tasks), "error": 0, "unsupported": 0}:
            raise ValueError(f"Failed {name}: {counts}")
        return
    out.mkdir(parents=True)
    uuids = []
    for label, rep in paths.items():
        work = out / label
        work.mkdir()
        invoke(
            ["tools.engaging_bench", "smoke", "--out", str(work), "--replica", str(rep)], work / "smoke.log"
        )
        marker = json.loads((work / "gpu-smoke-passed.json").read_text())
        if marker["identity"] != identity(rep):
            raise ValueError("Checkpoint or hardware changed")
        uuids.append(marker["identity"]["uuid"])
        p = work / "pilot/cumulative-risk"
        p.mkdir(parents=True)
        for stage in ("trace", "fast"):
            log = p / (stage + ".log")
            invoke(
                [
                    "tools.engaging_pilot",
                    "--out",
                    str(work),
                    "--replica",
                    str(rep),
                    "--policy",
                    "cumulative-risk",
                    "--stage",
                    stage,
                ],
                log,
            )
            if not any(
                " constructed over " in l and "(mode=hier)" in l for l in log.read_text().splitlines()
            ):
                raise ValueError("Risk smoke used the wrong worker")
    if len(set(uuids)) != 1:
        raise ValueError("Checkpoints were assigned different GPUs")
    write_json(
        out / "design.json",
        dict(
            order=CASES,
            pairs=PAIRS,
            policy=POLICIES["cumulative-risk"],
            width=48,
            rule="exact",
            script_sha256=digest(Path(__file__)),
            panel="confirmation",
        ),
    )
    rows = {}
    for case in CASES:
        dest = out / "confirmation" / case
        dest.mkdir(parents=True)
        log = dest / "run.log"
        invoke(
            [
                "tools.engaging.policy_factorial",
                "--base",
                str(paths["base"]),
                "--variant",
                str(paths["w8"]),
                "--out",
                str(out),
                "--case",
                case,
            ],
            log,
        )
        if any(" constructed over " in l and "(mode=hier)" in l for l in log.read_text().splitlines()) != (
            case != "direct"
        ):
            raise ValueError("Unexpected hierarchy activation")
        table = read_jsonl(dest / "method/records.jsonl")
        check_records(table, [p["prompt_id"] for p in panel("confirmation")])
        if case != "direct" and not all("hierarchy_outer_checks" in r["counters"] for r in table):
            raise ValueError("Missing actual outer-check counters")
        rows[case] = table
    write_json(out / "paired.json", {f"{a}_vs_{b}": comparison(rows[b], rows[a]) for b, a in PAIRS})


if __name__ == "__main__":
    main()
