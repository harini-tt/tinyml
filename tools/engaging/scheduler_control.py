"""Tune direct DFlash scheduler overlap and reserved context at the same request budget as hierarchy."""

import argparse
import json
import os
from pathlib import Path
from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run
from sglang_engine.runtime import sglang_runtime
from tools.engaging.development import invoke
from tools.engaging.variant_oracle import check_variants
from tools.engaging_bench import (
    check_records,
    configuration,
    digest,
    identity,
    monitor_gpu,
    panel,
)
from tools.engaging_stats import comparison
from tools.engaging_pilot import POLICIES

CONDITIONS = {
    "default": (False, 1088),
    "off-short": (True, 1088),
    "on-long": (False, 1280),
    "matched": (True, 1280),
}
MEASURED_CONDITIONS = {**CONDITIONS, "matched-risk": CONDITIONS["matched"]}


def configure(method, stage, case, precision, replica, gpu, out):
    study, trial = configuration(method, stage, replica, gpu, out)
    env = study["sglang"]["extra_env"]
    for flag in ("TINYML_HIER_TRACE", "TINYML_HIER_MARGIN", "TINYML_HIER_TIMING"):
        env.pop(flag, None)
    if method.startswith("dflash") and precision == "w8":
        env["TINYML_HIER_MODE"] = "draft-w8"
    role = "inner" if method.startswith("hier") else "target_drafted"
    disabled, limit = MEASURED_CONDITIONS[case]
    if case == "matched-risk":
        if method != "hier-exact" or precision != "w8":
            raise ValueError("The promoted policy requires the W8 exact hierarchy")
        env.update(POLICIES["cumulative-risk"])
    if role == "inner" and case not in ("matched", "matched-risk"):
        raise ValueError("Hierarchy requires its normal scheduler")
    flags = study["sglang"]["extra_args"].setdefault(role, [])
    while "--context-length" in flags:
        i = flags.index("--context-length")
        del flags[i : i + 2]
    while "--disable-overlap-schedule" in flags:
        flags.remove("--disable-overlap-schedule")
    if disabled:
        flags.append("--disable-overlap-schedule")
    if limit != 1088:
        flags.extend(["--context-length", str(limit)])
    return study, trial


def verify(rows, method, case):
    disable, limit = MEASURED_CONDITIONS[case]
    role = "inner" if method.startswith("hier") else "target_drafted"
    for r in rows:
        server = r["backend"]["servers"][role]
        if case == "matched-risk" and any(server["env"].get(k) != v for k, v in POLICIES["cumulative-risk"].items()):
            raise ValueError("The selected early-verification policy did not reach the server")
        args = server["argv"]
        contexts = [
            int(args[i + 1])
            for i, flag in enumerate(args)
            if flag == "--context-length"
        ]
        if (
            server["resolved"]["disable_overlap_schedule"] != disable
            or contexts[-1] != limit
            or r["prompt_tokens"] + r["generation_budget"] > 1024
        ):
            raise ValueError(
                "Effective scheduler, reserved context, or application budget differs"
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replica", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--precision", choices=("w8", "stock"), required=True)
    p.add_argument("--phase", choices=("confirmation", "evaluation"), required=True)
    p.add_argument("--worker", nargs=3, metavar=("METHOD", "CASE", "STAGE"))
    p.add_argument("--grade", type=Path)
    args = p.parse_args()
    out = args.out.resolve()
    phase = args.phase
    if args.grade:
        from tools.engaging_grade import publish_grades

        timed = json.loads((out / "paired.json").read_text())
        pairs = {k: k.split("_vs_") for k in timed}
        files = {
            m: out / phase / m / "method/records.jsonl"
            for pair in pairs.values()
            for m in pair
        }

        def analyze(tables):
            result = {
                k: comparison(tables[b], tables[a]) for k, (a, b) in pairs.items()
            }
            if any(
                v[d]["completion_time_speedup"]
                != timed[k][d]["completion_time_speedup"]
                for k, v in result.items()
                for d in v
            ):
                raise ValueError("Grading changed completion times")
            return result

        publish_grades(args.grade.resolve(), out, phase, files, analyze)
        return
    if args.worker:
        m, case, stage = args.worker
        run_stage = {"guard": "smoke", "development": "timing", phase: phase}[stage]
        info = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
        if info["job"] != os.environ["SLURM_JOB_ID"]:
            raise ValueError("GPU allocation differs")
        os.environ["TINYML_GPU_UUID"] = info["uuid"]
        dest = out / stage / (m + "-" + case)
        study, trial = configure(
            m, run_stage, case, args.precision, args.replica, info["gpu"], dest
        )
        prompts = panel(run_stage)
        with monitor_gpu(dest / "gpu.csv"):
            counts = run([trial], prompts, study, "sglang", str(dest / "method"))
        if counts != {"ok": len(prompts), "error": 0, "unsupported": 0}:
            raise ValueError(counts)
        return
    out.mkdir(parents=True)
    invoke(
        [
            "tools.engaging_bench",
            "smoke",
            "--replica",
            str(args.replica),
            "--out",
            str(out),
        ],
        out / "decoder.log",
    )
    info = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
    if info != identity(args.replica):
        raise ValueError("New allocation")
    write_json(
        out / "design.json",
        dict(
            precision=args.precision,
            conditions=CONDITIONS,
            promoted_exact_policy=(POLICIES["cumulative-risk"] if args.precision == "w8" else None),
            panel=phase,
            selection="fastest direct condition on 32 exact dev prompts; keep default within 1%",
            sha256=digest(Path(__file__)),
        ),
    )

    def measure(m, case, stage):
        d = out / stage / (m + "-" + case)
        d.mkdir(parents=True)
        invoke(
            [
                "tools.engaging.scheduler_control",
                "--replica",
                str(args.replica),
                "--out",
                str(out),
                "--precision",
                args.precision,
                "--phase",
                phase,
                "--worker",
                m,
                case,
                stage,
            ],
            d / "run.log",
        )
        rows = read_jsonl(d / "method/records.jsonl")
        check_records(
            rows,
            [
                p["prompt_id"]
                for p in panel(
                    {"guard": "smoke", "development": "timing", phase: phase}[stage]
                )
            ],
        )
        verify(rows, m, case)
        log = (d / "run.log").read_text()
        w8 = m.startswith("dflash") and args.precision == "w8"
        if ("tinyml draft W8 ready" in log) != w8 or (
            w8
            and not any(
                x in log
                for x in (
                    "tinyml draft W8 graph sampler installed",
                    "tinyml draft W8 eager sampler used",
                )
            )
        ):
            raise ValueError("Unexpected output projection")
        return rows

    def check(cases, name):
        tables = {m + "-" + case: measure(m, case, "guard") for m, case in cases}
        study, trial = configuration("bf16", "smoke", args.replica, info["gpu"], out)
        oracle = sglang_runtime(trial.experiment, study)
        try:
            result = check_variants(
                tables,
                oracle,
                {p["prompt_id"]: p for p in panel("smoke")},
                methods={m + "-" + case: m for m, case in cases},
            )
        finally:
            oracle.close()
        write_json(out / (name + "-smoke.json"), result)

    check([("dflash", k) for k in CONDITIONS], "exact")
    dev = {
        k: measure("dflash", k, "development")
        for k in ("off-short", "on-long", "matched", "default")
    }
    costs = {k: sum(r["latency_s"] for r in v) for k, v in dev.items()}
    chosen = next(
        c
        for c in ("default", "matched", "off-short", "on-long")
        if costs[c] <= min(costs.values()) * 1.01
    )
    conditions = list(dict.fromkeys(["default", "matched", chosen]))
    write_json(
        out / "selection.json",
        dict(
            chosen=chosen,
            seconds=costs,
            paired={c: comparison(dev["default"], v) for c, v in dev.items()},
        ),
    )
    check([("dflash-relaxed", c) for c in conditions], "relaxed")
    order = [("hier-exact", "matched"), ("dflash-relaxed", "default")]
    order += [("dflash", c) for c in conditions[::-1]] + [("hier-relaxed", "matched")]
    order += [("dflash-relaxed", c) for c in conditions if c != "default"]
    if args.precision == "w8":
        check([("hier-exact", "matched-risk")], "promoted-policy")
        order.append(("hier-exact", "matched-risk"))
    timed = {m + "-" + c: measure(m, c, phase) for m, c in order}
    pairs = [
        (h + "-matched", direct + "-" + c)
        for h, direct in (("hier-exact", "dflash"), ("hier-relaxed", "dflash-relaxed"))
        for c in conditions
    ]
    pairs += [
        (m + "-" + c, m + "-default")
        for m in ("dflash", "dflash-relaxed")
        for c in conditions
        if c != "default"
    ]
    if args.precision == "w8":
        pairs.append(("hier-exact-matched-risk", "hier-exact-matched"))
        pairs.extend(("hier-exact-matched-risk", "dflash-" + c) for c in conditions)
    write_json(
        out / "paired.json",
        {a + "_vs_" + b: comparison(timed[b], timed[a]) for a, b in pairs},
    )


if __name__ == "__main__":
    main()
