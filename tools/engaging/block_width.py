"""Compare shorter learned draft blocks with the trained width on the selected engines."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run
from sglang_engine.runtime import sglang_runtime
from tools.engaging.development import invoke
from tools.engaging.variant_oracle import check_variants
from tools.engaging.scheduler_control import configure, verify
from tools.engaging_bench import (
    check_records,
    configuration,
    digest,
    identity,
    monitor_gpu,
    panel,
)
from tools.engaging_stats import comparison

WIDTHS = (16, 12, 8)
ENGINES = ("dflash", "hier-exact")
STAGES = {"guard": "smoke", "development": "timing", "confirmation": "confirmation"}


def settings(method, design):
    hierarchy = method.startswith("hier")
    return (
        "matched" if hierarchy else design["scheduler"],
        design["body"]["hier-exact" if hierarchy else "dflash"],
    )


def label(method, width):
    return f"{method}-b{width}"


def choose(rows):
    options = {w: comparison(rows[16], rows[w]) for w in WIDTHS}

    def eligible(w):
        return w == 16 or (
            options[w]["all"]["completion_time_speedup"]["estimate"] >= 1.03
            and min(
                options[w][d]["completion_time_speedup"]["estimate"]
                for d in ("gsm8k", "humaneval")
            )
            >= 0.95
        )

    seconds = {w: sum(r["latency_s"] for r in rows[w]) for w in WIDTHS}
    best = min(seconds[w] for w in WIDTHS if eligible(w))
    picked = next(w for w in WIDTHS if eligible(w) and seconds[w] <= 1.01 * best)
    return dict(selected=picked, seconds=seconds, versus_trained_block=options)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--replica", required=True, type=Path)
    p.add_argument("--packed", required=True, type=Path)
    p.add_argument("--body", required=True, type=Path)
    p.add_argument("--scheduler", required=True, type=Path)
    p.add_argument("--worker", nargs=3, metavar=("STAGE", "METHOD", "WIDTH"))
    args = p.parse_args()
    out = args.out.resolve()
    load = lambda f: json.loads(f.read_text())
    if args.worker:
        stage, m, w = args.worker
        width = int(w)
        if width not in WIDTHS or m not in (*ENGINES, "dflash-relaxed", "hier-relaxed"):
            raise ValueError("Unknown block condition")
        info = load(out / "gpu-smoke-passed.json")["identity"]
        if info["job"] != os.environ["SLURM_JOB_ID"]:
            raise ValueError("Worker and initial gate used different allocations")
        os.environ["TINYML_GPU_UUID"] = info["uuid"]
        options = load(out / "design.json")
        sched, body = settings(m, options)
        dest = out / stage / label(m, width)
        study, trial = configure(
            m, STAGES[stage], sched, "w8", args.replica, info["gpu"], dest
        )
        trial = replace(trial, schedule=replace(trial.schedule, block_size=width))
        if body != "bf16":
            study["sglang"]["checkpoints"]["qwen3_8b/drafter/" + body] = str(
                args.packed / body
            )
            trial = replace(
                trial, experiment=replace(trial.experiment, head_precision=body)
            )
        prompts = panel(STAGES[stage])
        with monitor_gpu(dest / "gpu.csv"):
            counts = run([trial], prompts, study, "sglang", str(dest / "method"))
        if counts != {"ok": len(prompts), "error": 0, "unsupported": 0}:
            raise ValueError(counts)
        return
    out.mkdir(parents=True)
    scheduler = load(args.scheduler)
    bodies = load(args.body)
    pack = load(args.packed / "body-packed.json")
    selected = {m: bodies[m]["selected"] for m in ENGINES}
    for prec in set(selected.values()) - {"bf16"}:
        if any(
            digest(args.packed / prec / f) != h
            for f, h in pack["variants"][prec]["shards"].items()
        ):
            raise ValueError("Changed learned draft weights")
    design = dict(
        scheduler=scheduler["chosen"],
        body=selected,
        trained_width=16,
        widths=WIDTHS,
        scheduler_sha256=digest(args.scheduler),
        body_sha256=digest(args.body),
        pack_sha256=digest(args.packed / "body-packed.json"),
        script_sha256=digest(Path(__file__)),
        rule="Exact development gain at least 3% overall, neither domain worse than 5%; prefer larger block within 1% of fastest eligible time.",
    )
    write_json(out / "design.json", design)
    invoke(
        [
            "tools.engaging_bench",
            "smoke",
            "--replica",
            str(args.replica),
            "--out",
            str(out),
        ],
        out / "ordinary-decoder.log",
    )
    info = load(out / "gpu-smoke-passed.json")["identity"]
    if info != identity(args.replica):
        raise ValueError("Changed GPU or model")
    base = [
        "tools.engaging.block_width",
        "--out",
        str(out),
        "--replica",
        str(args.replica),
        "--packed",
        str(args.packed),
        "--scheduler",
        str(args.scheduler),
        "--body",
        str(args.body),
    ]

    def measure(stage, m, w):
        dest = out / stage / label(m, w)
        dest.mkdir(parents=True)
        invoke([*base, "--worker", stage, m, str(w)], dest / "run.log")
        rows = read_jsonl(dest / "method/records.jsonl")
        check_records(rows, [r["prompt_id"] for r in panel(STAGES[stage])])
        sched, body = settings(m, design)
        verify(rows, m, sched)
        role = "inner" if m.startswith("hier") else "target_drafted"
        for row in rows:
            argv = row["backend"]["servers"][role]["argv"]
            if argv[argv.index("--speculative-num-draft-tokens") + 1] != str(w):
                raise ValueError("Different draft width")
            if body != "bf16" and str(args.packed / body) not in argv:
                raise ValueError("Different draft weights")
        log = (dest / "run.log").read_text()
        if m.startswith("dflash") and (
            "tinyml draft W8 ready" not in log
            or not any(
                s in log
                for s in (
                    "tinyml draft W8 graph sampler installed",
                    "tinyml draft W8 eager sampler used",
                )
            )
        ):
            raise ValueError("Draft projection inactive")
        return rows

    def guard(cases, path):
        actual = {label(m, w): measure("guard", m, w) for m, w in cases}
        study, trial = configuration("bf16", "smoke", args.replica, info["gpu"], out)
        oracle = sglang_runtime(trial.experiment, study)
        try:
            proof = check_variants(
                actual,
                oracle,
                {r["prompt_id"]: r for r in panel("smoke")},
                methods={label(m, w): m for m, w in cases},
            )
        finally:
            oracle.close()
        write_json(path, proof)

    order = [
        ("dflash", 16),
        ("hier-exact", 8),
        ("dflash", 12),
        ("hier-exact", 16),
        ("dflash", 8),
        ("hier-exact", 12),
    ]
    guard(order, out / "exact-width-smoke.json")
    dev = {k: measure("development", *k) for k in reversed(order)}
    chosen = {m: choose({w: dev[m, w] for w in WIDTHS}) for m in ENGINES}
    write_json(out / "selection.json", chosen)
    if all(v["selected"] == 16 for v in chosen.values()):
        return
    pairs = []
    for a, b in [("hier-exact", "dflash"), ("hier-relaxed", "dflash-relaxed")]:
        wa, wb = chosen["hier-exact"]["selected"], chosen["dflash"]["selected"]
        pairs.append(((a, wa), (b, wb)))
        if wa != 16:
            pairs.append(((a, wa), (a, 16)))
        if wb != 16:
            pairs.append(((b, wb), (b, 16)))
    cases = list(dict.fromkeys(k for pair in pairs for k in pair))
    guard([k for k in cases if "relaxed" in k[0]], out / "relaxed-width-smoke.json")
    rows = {k: measure("confirmation", *k) for k in cases}
    write_json(
        out / "paired.json",
        {
            label(*a) + "_vs_" + label(*b): comparison(rows[b], rows[a])
            for a, b in pairs
        },
    )


if __name__ == "__main__":
    main()
