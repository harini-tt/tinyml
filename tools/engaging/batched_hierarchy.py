"""Test exact multi-request hierarchical decoding with three synchronous draft rounds."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

from data import read_jsonl, write_json
from sglang_engine.runtime import sglang_runtime
from tools.engaging.backlog import execute_case, ordered_tasks
from tools.engaging.variant_oracle import check_variants
from tools.engaging.development import invoke
from tools.engaging_bench import (
    check_records,
    configuration,
    digest,
    identity,
)

CASES = (
    "w8-direct-2",
    "r3-hier-2",
    "r3-hier-1",
    "w8-early-hier",
    "w8-direct-4",
    "r3-hier-4",
)

# Paper replication: hold the three-round policy fixed for all four occupancies.
BATCH_GRID = os.getenv("TINYML_TEAM_BATCH_GRID") == "1"
if BATCH_GRID:
    CASES = tuple(name for n in (2,8,1,4) for name in (f"w8-direct-{n}", f"r3-hier-{n}"))


def replay_lanes(rows, cycles, concurrency):
    by = defaultdict(list)
    for cycle in cycles:
        by[cycle["request"]].append(cycle)
    peak = continued = mixed = 0
    for r in rows:
        saved = by[r["request_id"]]
        output = []
        origin = None
        for idx, c in enumerate(saved):
            d, b = c["candidates"], c["best"]
            if not d or len(d) != len(b) or len(d) > min(48, c["remaining"]):
                raise ValueError("Invalid candidate slice for the request")
            a = next(
                (k for k, (x, y) in enumerate(zip(d, b, strict=True)) if x != y), len(d)
            )
            em = d[:a] + b[a : a + 1]
            if c["accepted"] != a or c["emitted"] != em:
                raise ValueError("Batched BF16 decision differs from its trace")
            if origin is None:
                origin = c["start"]
            if (
                c["start"] != origin + len(output)
                or c["remaining"] != r["generation_budget"] - len(output) - 1
            ):
                raise ValueError("Wrong per-request state or cap")
            peak = max(peak, c["batch_size"])
            if c["batch_size"] > 1:
                mixed += 1
            continued += a < len(d) and idx < len(saved) - 1
            output += em
        if output != r["token_ids"][1:]:
            raise ValueError("Lane trace does not reproduce submitted request")
    if peak != concurrency or (concurrency > 1 and not mixed) or continued == 0:
        raise ValueError(
            f"Expected active concurrency {concurrency} and a continued rejection, got peak {peak} and {continued}"
        )
    return dict(
        peak_lanes=peak, continued_rejections=continued, multi_lane_cycles=mixed
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replica", type=Path, required=True)
    parser.add_argument("--worker", nargs=2)
    parser.add_argument("--grade", type=Path)
    a = parser.parse_args()
    out, rep = a.out.resolve(), a.replica.resolve()

    def read(f):
        return json.loads(f.read_text())

    if a.grade:
        from tools.engaging_grade import publish_grades

        result = read(out / "summary.json")
        files = {
            s + "-" + m: out / s / m / "records.jsonl"
            for s, methods in result["timing"].items()
            for m in methods
            if s.startswith("confirm-")
        }
        if files:
            scores = lambda tab: {
                n: {
                    d: sum(x["correct"] for x in r if x["dataset"] == d)
                    for d in ("gsm8k", "mbpp")
                }
                for n, r in tab.items()
            }
            publish_grades(
                a.grade,
                out,
                "confirmation",
                files,
                scores,
                task_ids=[p["prompt_id"] for p in ordered_tasks(True)],
            )
        return
    if a.worker:
        case, stage = a.worker
        proof = read(out / "gpu-smoke-passed.json")["identity"]
        if proof["job"] != os.environ["SLURM_JOB_ID"] or case not in CASES:
            raise ValueError("Different allocation or case")
        os.environ["TINYML_GPU_UUID"] = proof["uuid"]
        dest = out / stage / case
        kwargs = {}
        name = case
        if case.startswith("r3-hier-"):
            name = "w8-hier"
            kwargs.update(
                fixed_rounds=3,
                hier_concurrency=int(case[-1]),
                lane_trace=dest / "cycles.jsonl" if stage == "guard-traced" else None,
            )
        execute_case(
            name,
            "guard" if stage.startswith("guard") else stage,
            rep,
            proof["gpu"],
            dest,
            **kwargs,
        )
        return
    out.mkdir(parents=True)
    invoke(
        ["tools.engaging_bench", "smoke", "--replica", str(rep), "--out", str(out)],
        out / "decoder.log",
    )
    proof = read(out / "gpu-smoke-passed.json")["identity"]
    if proof != identity(rep) or proof["gpu"] != "NVIDIA RTX A6000":
        raise ValueError("Expected A6000 native W8 smoke")
    write_json(
        out / "design.json",
        dict(
            cases=CASES,
            development_ids=[p["prompt_id"] for p in ordered_tasks()],
            confirmation_ids=[p["prompt_id"] for p in ordered_tasks(True)],
            source=digest(Path(__file__)),
            rule=("all smoke-passing sizes on the same held-out tasks" if BATCH_GRID else
                  "advance smallest concurrency beating same-batch W8 direct and serial W8 early hierarchy by 3% in both orders"),
        ),
    )

    def measure(case, stage):
        dest = out / stage / case
        dest.mkdir(parents=True)
        invoke(
            [
                "tools.engaging.batched_hierarchy",
                "--out",
                str(out),
                "--replica",
                str(rep),
                "--worker",
                case,
                stage,
            ],
            dest / "run.log",
        )
        log = (dest / "run.log").read_text()
        if (
            case.startswith("r3-")
            and f"tinyml fixed-round BF16 verification active: lanes={case[-1]} rounds=3"
            not in log
        ):
            raise ValueError("Full native verifier batch did not activate")
        if case.startswith("w8-direct") and (
            "tinyml draft W8 ready" not in log
            or not any(
                k in log
                for k in (
                    "tinyml draft W8 graph sampler installed",
                    "tinyml draft W8 eager sampler used",
                )
            )
        ):
            raise ValueError("Wrong direct draft projection")
        rows = read_jsonl(dest / "records.jsonl")
        tasks = ordered_tasks(stage.startswith("confirm-"))
        if stage.startswith("guard"):
            tasks = tasks[:8]
        ids = [p["prompt_id"] for p in tasks]
        check_records(rows, ids)
        if ids != [r["prompt_id"] for r in rows]:
            raise ValueError("Wrong request order")
        return rows

    guards = {}
    traces = {}
    for case in CASES:
        if case.startswith("r3-"):
            r = measure(case, "guard-traced")
            traces[case] = replay_lanes(
                r,
                read_jsonl(out / "guard-traced" / case / "cycles.jsonl"),
                int(case[-1]),
            )
            guards[case + "-traced"] = r
        guards[case] = measure(case, "guard")
    study, trial = configuration("bf16", "smoke", rep, proof["gpu"], out)
    rt = sglang_runtime(trial.experiment, study)
    try:
        scored = check_variants(
            guards,
            rt,
            {p["prompt_id"]: p for p in ordered_tasks()},
            {k: "dflash" if k.startswith("w8-direct") else "hier-exact" for k in guards},
        )
    finally:
        rt.close()
    write_json(out / "lanes-smoke.json", dict(traces=traces, replay=scored))

    def order(label, methods):
        times = {}
        for m in methods:
            rows = measure(m, label)
            groups = read(out / label / m / "groups.json")
            times[m] = dict(
                seconds=sum(g["elapsed_s"] for g in groups),
                tokens=sum(r["completion_tokens"] for r in rows),
            )
        return times

    if BATCH_GRID:
        timed = {label:order(label, methods) for label,methods in
                 (("confirm-forward",CASES),("confirm-reverse",reversed(CASES)))}
        write_json(out/"summary.json",dict(timing=timed, sizes=[1,2,4,8], policy="exact fixed three rounds"))
        return
    timed = {
        "forward": order("forward", CASES),
        "reverse": order("reverse", reversed(CASES)),
    }
    selected = next(
        (
            n
            for n in (2, 4)
            if all(
                min(d[f"w8-direct-{n}"]["seconds"], d["w8-early-hier"]["seconds"])
                >= 1.03 * d[f"r3-hier-{n}"]["seconds"]
                for d in timed.values()
            )
        ),
        None,
    )
    if selected:
        methods = (f"r3-hier-{selected}", f"w8-direct-{selected}", "w8-early-hier")
        timed["confirm-forward"] = order("confirm-forward", methods)
        timed["confirm-reverse"] = order("confirm-reverse", reversed(methods))
    write_json(out / "summary.json", dict(timing=timed, selected=selected))


if __name__ == "__main__":
    main()
