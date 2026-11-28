"""Test compression of the learned DFlash layers with matched, optimized vocabulary projections."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from data import read_jsonl, write_json
from run import run
from sglang_engine.runtime import sglang_runtime
from tools.engaging_bench import (
    check_records,
    configuration,
    digest,
    identity,
    monitor_gpu,
    oracle_check,
    panel,
)
from tools.engaging.development import invoke
from tools.engaging_stats import comparison

DEV = (
    ("dflash", "bf16"),
    ("hier-exact", "int8"),
    ("dflash", "int4"),
    ("hier-exact", "bf16"),
    ("dflash", "int8"),
    ("hier-exact", "int4"),
)


def store(out, stage, method, precision):
    return out / stage / (method + "-" + precision)


def selection(tables, method):
    baseline = tables[method, "bf16"]
    options = {}
    for precision in ("bf16", "int8", "int4"):
        r = tables[method, precision]
        contrast = comparison(baseline, r)
        good = contrast["all"]["completion_time_speedup"]["estimate"] >= 1.03 and all(
            contrast[d]["completion_time_speedup"]["estimate"] >= 0.95
            for d in ("gsm8k", "humaneval")
        )
        options[precision] = dict(
            seconds=sum(x["latency_s"] for x in r),
            comparisons=contrast,
            eligible=(precision == "bf16" or good),
        )
    best = min(x["seconds"] for x in options.values() if x["eligible"])
    selected = next(
        k for k, v in options.items() if v["eligible"] and v["seconds"] <= 1.01 * best
    )
    return dict(selected=selected, options=options)


def read_worker(method, precision, stage, args):
    out = args.out
    proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
    if proof["job"] != os.environ["SLURM_JOB_ID"]:
        raise ValueError("Worker on different GPU")
    os.environ["TINYML_GPU_UUID"] = proof["uuid"]
    dest = store(out, stage, method, precision)
    bench_stage = {
        "guard": "smoke",
        "development": "timing",
        "confirmation": "confirmation",
    }[stage]
    study, trial = configuration(method, bench_stage, args.replica, proof["gpu"], dest)
    env = study["sglang"]["extra_env"]
    for k in ("TINYML_HIER_TRACE", "TINYML_HIER_MARGIN", "TINYML_HIER_TIMING"):
        env.pop(k, None)
    if method.startswith("dflash"):
        env["TINYML_HIER_MODE"] = "draft-w8"
    if precision != "bf16":
        study["sglang"]["checkpoints"]["qwen3_8b/drafter/" + precision] = str(
            args.packed / precision
        )
        trial = replace(
            trial, experiment=replace(trial.experiment, head_precision=precision)
        )
    prompts = panel(bench_stage)
    with monitor_gpu(dest / "gpu.csv"):
        counted = run([trial], prompts, study, "sglang", str(dest / "method"))
    if counted != {"ok": len(prompts), "unsupported": 0, "error": 0}:
        raise ValueError(counted)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--replica", type=Path)
    p.add_argument("--packed", type=Path)
    p.add_argument("--worker", nargs=3, metavar=("METHOD", "PRECISION", "STAGE"))
    p.add_argument("--grade", type=Path, metavar="IMAGE")
    args = p.parse_args()
    args.out = args.out.resolve()
    out = args.out
    if args.grade:
        from tools.engaging_grade import publish_grades

        chosen = json.loads((out / "selection.json").read_text())
        if all(v["selected"] == "bf16" for v in chosen.values()):
            return
        contrasts = json.loads((out / "paired.json").read_text())
        pairs = {k: tuple(k.split("_vs_")) for k in contrasts}
        names = sorted({m for pair in pairs.values() for m in pair})
        files = {m: out / "confirmation" / m / "method/records.jsonl" for m in names}

        def analyze(rows):
            rep = {k: comparison(rows[b], rows[a]) for k, (a, b) in pairs.items()}
            if any(
                v[ds]["completion_time_speedup"]
                != contrasts[k][ds]["completion_time_speedup"]
                for k, v in rep.items()
                for ds in v
            ):
                raise ValueError("Grading changed speed")
            return rep

        publish_grades(args.grade.resolve(), out, "confirmation", files, analyze)
        return
    if args.worker:
        read_worker(*args.worker, args)
        return
    out.mkdir(parents=True)
    pack = json.loads((args.packed / "body-packed.json").read_text())
    for prec, rep in pack["variants"].items():
        if len(rep["packed"]) != 20 or any(
            digest(args.packed / prec / k) != h for k, h in rep["shards"].items()
        ):
            raise ValueError("Packed drafter body differs from its export")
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
    proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
    if proof != identity(args.replica):
        raise ValueError("GPU or replica changed")
    write_json(
        out / "design.json",
        dict(
            pack_sha256=digest(args.packed / "body-packed.json"),
            development_order=DEV,
            rule="fastest eligible within 1%, BF16 then 8 then 4; >=1.03 overall and >=.95 each domain to promote",
            script_sha256=digest(Path(__file__)),
        ),
    )

    def collect(method, precision, stage):
        d = store(out, stage, method, precision)
        d.mkdir(parents=True)
        invoke(
            [
                "tools.engaging.drafter_body",
                "--replica",
                str(args.replica),
                "--packed",
                str(args.packed),
                "--out",
                str(out),
                "--worker",
                method,
                precision,
                stage,
            ],
            d / "run.log",
        )
        rows = read_jsonl(d / "method/records.jsonl")
        check_records(
            rows,
            [
                r["prompt_id"]
                for r in panel(
                    {
                        "guard": "smoke",
                        "development": "timing",
                        "confirmation": "confirmation",
                    }[stage]
                )
            ],
        )
        log = (d / "run.log").read_text()
        if method.startswith("dflash") and (
            "tinyml draft W8 ready" not in log
            or not any(
                msg in log
                for msg in (
                    "tinyml draft W8 graph sampler installed",
                    "tinyml draft W8 eager sampler used",
                )
            )
        ):
            raise ValueError("Missing vocabulary projection")
        for r in rows:
            if r["trial"]["experiment"]["head_precision"] != precision:
                raise ValueError("Wrong head precision")
            role = "target_drafted" if method.startswith("dflash") else "inner"
            argv = r["backend"]["servers"][role]["argv"]
            if precision != "bf16" and (
                argv[argv.index("--speculative-draft-model-path") + 1]
                != str(args.packed / precision)
                or argv[argv.index("--speculative-draft-model-quantization") + 1]
                != "compressed-tensors"
            ):
                raise ValueError("Wrong serving arguments")
        return rows

    def guard(cases):
        groups = {m + "-" + s: collect(m, s, "guard") for m, s in cases}
        study, trial = configuration("bf16", "smoke", args.replica, proof["gpu"], out)
        oracle = sglang_runtime(trial.experiment, study)
        try:
            return oracle_check(
                groups,
                oracle,
                {r["prompt_id"]: r for r in panel("smoke")},
                policy_deltas={
                    m + "-" + s: (1.0 if "relaxed" in m else 0.0) for m, s in cases
                },
            )
        finally:
            oracle.close()

    write_json(out / "body-smoke.json", guard(DEV))
    tables = {key: collect(*key, "development") for key in DEV}
    choices = {m: selection(tables, m) for m in ("dflash", "hier-exact")}
    write_json(out / "selection.json", choices)
    selected = {m: v["selected"] for m, v in choices.items()}
    if all(s == "bf16" for s in selected.values()):
        return
    chosen_direct, chosen_hier = selected["dflash"], selected["hier-exact"]
    designs = [
        ("hier-exact", chosen_hier),
        ("dflash", "bf16"),
        ("dflash", chosen_direct),
        ("hier-exact", "bf16"),
        ("dflash-relaxed", "bf16"),
        ("hier-relaxed", chosen_hier),
        ("dflash-relaxed", chosen_direct),
        ("hier-relaxed", "bf16"),
    ]
    designs = list(dict.fromkeys(designs))
    write_json(
        out / "relaxed-body-smoke.json",
        guard([x for x in designs if "relaxed" in x[0]]),
    )
    rows = {m + "-" + s: collect(m, s, "confirmation") for m, s in designs}
    pairs = [
        (f"hier-exact-{chosen_hier}", f"dflash-{chosen_direct}"),
        (f"hier-relaxed-{chosen_hier}", f"dflash-relaxed-{chosen_direct}"),
    ]
    pairs.extend((m + "-" + s, m + "-bf16") for m, s in designs if s != "bf16")
    write_json(
        out / "paired.json",
        {a + "_vs_" + b: comparison(rows[b], rows[a]) for a, b in pairs},
    )


if __name__ == "__main__":
    main()
