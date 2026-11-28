"""Screen a single BF16 prompt forward with copied prompt KV and DFlash hidden features."""

import argparse
from pathlib import Path
import os
import json
from data import read_jsonl, write_json
from tools.engaging.development import invoke
from tools.engaging_bench import check_records, panel, digest, identity
from tools.engaging.context_sweep import METHODS, LENGTHS, CACHE
from tools.engaging_stats import comparison


def paired(out, stage):
    methods = ("direct", "ordinary", "seeded")

    def folder(m):
        arm = "seeded" if m == "seeded" else "ordinary"
        name = "dflash" if m == "direct" else "hier-exact"
        return out / arm / stage / name / "records.jsonl"

    tables = {m: read_jsonl(folder(m)) for m in methods}
    report = {}
    for n in LENGTHS:
        for cache in CACHE:
            rows = {
                m: [r for r in values if r["length"] == n and r["cache"] == cache]
                for m, values in tables.items()
            }
            inputs = [
                {v["prompt_id"]: v["input_sha256"] for v in rr} for rr in rows.values()
            ]
            if any(len(v) != 32 or v != inputs[0] for v in inputs):
                raise ValueError("Different context problems")
            pairs = {}
            for a, b in [
                ("seeded", "ordinary"),
                ("seeded", "direct"),
                ("ordinary", "direct"),
            ]:
                pairs[f"{a}_vs_{b}"] = dict(
                    completion=comparison(rows[b], rows[a]),
                    first_token=comparison(
                        [dict(r, latency_s=r["ttft_s"]) for r in rows[b]],
                        [dict(r, latency_s=r["ttft_s"]) for r in rows[a]],
                    )["all"]["completion_time_speedup"],
                )
            report[f"{n or 'natural'}-{cache}"] = pairs
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--replica", required=True, type=Path)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True)
    quick = out / "loader"
    quick.mkdir()
    os.environ.update(TINYML_HIER_SHARED_PREFILL="1", TINYML_HIER_CHECK_PREFILL_KV="1")
    invoke(
        [
            "tools.engaging_bench",
            "one",
            "--stage",
            "smoke-fast",
            "--method",
            "hier-exact",
            "--replica",
            str(a.replica),
            "--gpu",
            "shared-prefill-loader",
            "--out",
            str(quick),
        ],
        quick / "run.log",
    )
    check_records(
        read_jsonl(quick / "hier-exact/records.jsonl"),
        [p["prompt_id"] for p in panel("smoke")],
    )
    if "verified copies=True" not in (quick / "run.log").read_text():
        raise ValueError("Missing verified native row copies")
    for arm in ("seeded", "ordinary"):
        target = out / arm
        target.mkdir()
        os.environ["TINYML_HIER_SHARED_PREFILL"] = str(int(arm == "seeded"))
        os.environ["TINYML_HIER_CHECK_PREFILL_KV"] = str(int(arm == "seeded"))
        invoke(
            [
                "tools.engaging_bench",
                "smoke",
                "--replica",
                str(a.replica),
                "--out",
                str(target),
            ],
            target / "gate.log",
        )
        if json.loads((target / "gpu-smoke-passed.json").read_text())[
            "identity"
        ] != identity(a.replica):
            raise ValueError("Smoke and trial differ")
        for m in METHODS:
            stage = target / "guard" / m
            stage.mkdir(parents=True)
            invoke(
                [
                    "tools.engaging.context_sweep",
                    "--out",
                    str(target),
                    "--replica",
                    str(a.replica),
                    "--worker",
                    m,
                    "guard",
                ],
                stage / "run.log",
            )
        invoke(
            [
                "tools.engaging.context_sweep",
                "--out",
                str(target),
                "--replica",
                str(a.replica),
                "--verify",
            ],
            target / "guard-oracle.log",
        )
        if (
            "verified copies=True" in (target / "guard/hier-exact/run.log").read_text()
        ) != (arm == "seeded"):
            raise ValueError("Wrong prompt-cache path")
    proof = {
        arm: digest(out / arm / "gpu-smoke-passed.json")
        for arm in ("ordinary", "seeded")
    }
    write_json(
        out / "prefill-smoke.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],
            gates=proof,
            long_gates={arm: digest(out / arm / "long-smoke.json") for arm in proof},
            script_sha256=digest(Path(__file__)),
        ),
    )
    os.environ["TINYML_HIER_CHECK_PREFILL_KV"] = "0"
    results = {}
    order = [
        ("seeded", "hier-exact"),
        ("ordinary", "dflash"),
        ("ordinary", "hier-exact"),
    ]
    for stage, pairs in [("forward", order), ("reverse", reversed(order))]:
        for arm, m in pairs:
            os.environ["TINYML_HIER_SHARED_PREFILL"] = str(int(arm == "seeded"))
            d = out / arm / stage / m
            d.mkdir(parents=True)
            invoke(
                [
                    "tools.engaging.context_sweep",
                    "--out",
                    str(out / arm),
                    "--replica",
                    str(a.replica),
                    "--worker",
                    m,
                    stage,
                ],
                d / "run.log",
            )
            if ("verified copies=False" in (d / "run.log").read_text()) != (
                arm == "seeded"
            ):
                raise ValueError("Unexpected timed copy mode")
        results[stage] = paired(out, stage)
    write_json(out / "prefill-results.json", results)


if __name__ == "__main__":
    main()
