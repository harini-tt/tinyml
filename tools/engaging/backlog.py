"""Compare single-request hierarchy latency with the time to drain a fixed backlog under stock batching."""

import argparse
import json
import os
from pathlib import Path
import random
from time import perf_counter
from uuid import uuid4

from data import format_prompt, read_jsonl, write_json, write_jsonl
from sglang_engine import launch
from sglang_engine.client import fill_request
from sglang_engine.runtime import SGLangRuntime, sglang_runtime
from tools.engaging.development import invoke
from tools.engaging_bench import configuration, digest, identity, monitor_gpu, oracle_check, panel

CASES = ("dflash-2", "w8-hier", "dflash-4", "q276-hier", "dflash-8", "dflash-1")


def ordered_tasks():
    by = {}
    for p in panel("timing"):
        by.setdefault(p["dataset"], []).append(p)
    rng = random.Random(22701)
    for seq in by.values():
        rng.shuffle(seq)
    if sorted(map(len, by.values())) != [16, 16]:
        raise ValueError("Expected the balanced 32-prompt calibration set")
    return [v for pair in zip(by["gsm8k"], by["humaneval"], strict=True) for v in pair]


def execute_case(case, stage, replica, gpu, dest):
    import sglang
    from sglang.srt.server_args import prepare_server_args

    method = "dflash" if case.startswith("dflash") else "hier-exact"
    batch = int(case.rsplit("-", 1)[1]) if method == "dflash" else 1
    study, trial = configuration(method, "smoke-fast", replica, gpu, dest)
    rt = SGLangRuntime(trial.experiment, study)
    spec = rt._server_spec("target_drafted" if method == "dflash" else "inner", 16)
    argv = launch.argv(spec)
    argv[argv.index("--max-running-requests") + 1] = str(batch)
    os.environ.update(launch.environment(spec))
    engine = sglang.Engine(server_args=prepare_server_args(argv))
    eos = rt.eos_token_ids
    tasks = ordered_tasks()
    if stage == "guard":
        tasks = [
            dict(p, max_new_tokens=n)
            for p, n in zip(tasks[:8], (64, 48, 1, 2, 32, 40, 16, 24), strict=True)
        ]

    def request(p):
        prefix = rt.encode(format_prompt(p), False)
        cap = min(1024 - len(prefix), p.get("max_new_tokens", 1024) if stage == "guard" else 1024)
        return fill_request(prefix, cap, eos)

    plans = [(p, request(p)) for p in tasks]
    rows, groups = [], []
    try:
        # The disjoint warm-up activates every lane and the configuration's graph before timing.
        warm = [
            list(rt.encode(f"Explain how dew forms on grass, using example {n}.", False))
            for n in range(batch)
        ]
        engine.generate(
            input_ids=warm, sampling_params=[fill_request(t, 16, eos)["sampling_params"] for t in warm]
        )
        with monitor_gpu(dest / "gpu.csv"):
            for i in range(0, len(plans), batch):
                group = plans[i : i + batch]
                rids = [uuid4().hex for _ in group]
                t = perf_counter()
                results = engine.generate(
                    input_ids=[req["input_ids"] for _, req in group],
                    sampling_params=[req["sampling_params"] for _, req in group],
                    rid=rids,
                )
                elapsed = perf_counter() - t
                if isinstance(results, dict):
                    results = [results]
                if [r["meta_info"]["id"] for r in results] != rids:
                    raise ValueError("Batch response IDs differ from the submitted order")
                groups.append(
                    dict(
                        first=i, size=len(group), elapsed_s=elapsed, ids=[p["prompt_id"] for p, _ in group]
                    )
                )
                for (p, req), result in zip(group, results, strict=True):
                    ids = result["output_ids"]
                    cap = req["sampling_params"]["max_new_tokens"]
                    if (
                        not 0 < len(ids) <= cap
                        or any(x in eos for x in ids[:-1])
                        or (len(ids) < cap and ids[-1] not in eos)
                    ):
                        raise ValueError("Invalid continuation or stopping")
                    meta = result["meta_info"]
                    rows.append(
                        dict(
                            prompt_id=p["prompt_id"],
                            dataset=p["dataset"],
                            token_ids=ids,
                            generation_budget=cap,
                            request_id=meta["id"],
                            cached_tokens=meta.get("cached_tokens"),
                            verify_steps=meta.get("spec_verify_ct"),
                        )
                    )
    finally:
        engine.shutdown()
        rt.close()
    if not any((r["verify_steps"] or 0) > 0 for r in rows):
        raise ValueError("SGLang returned no speculative verification counts")
    write_jsonl(dest / "records.jsonl", rows)
    write_json(dest / "groups.json", groups)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--variant", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worker", nargs=2)
    args = p.parse_args()
    out, base, variant = args.out.resolve(), args.base.resolve(), args.variant.resolve()
    if args.worker:
        case, stage = args.worker
        proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
        if proof["job"] != os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Wrong worker allocation")
        os.environ["TINYML_GPU_UUID"] = proof["uuid"]
        execute_case(case, stage, variant if case == "w8-hier" else base, proof["gpu"], out / stage / case)
        return
    out.mkdir(parents=True)
    invoke(
        ["tools.engaging_bench", "smoke", "--replica", str(variant), "--out", str(out)], out / "decoder.log"
    )
    proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
    if proof != identity(variant):
        raise ValueError("Wrong allocation")
    write_json(
        out / "design.json",
        dict(
            order=CASES,
            repeat_order=list(reversed(CASES)),
            ids=[p["prompt_id"] for p in ordered_tasks()],
            parent=identity(base)["replica"],
            script_sha256=digest(Path(__file__)),
            metric="sum of elapsed times per fixed-size submitted group",
        ),
    )

    def measure(case, stage):
        dest = out / stage / case
        dest.mkdir(parents=True)
        invoke(
            [
                "tools.engaging.backlog",
                "--base",
                str(base),
                "--variant",
                str(variant),
                "--out",
                str(out),
                "--worker",
                case,
                stage,
            ],
            dest / "run.log",
        )
        text = (dest / "run.log").read_text()
        has_hier = any(" constructed over " in line and "(mode=hier)" in line for line in text.splitlines())
        if has_hier != case.endswith("-hier"):
            raise ValueError("Wrong worker for backlog study")
        return read_jsonl(dest / "records.jsonl")

    controls = {case: measure(case, "guard") for case in CASES}
    study, trial = configuration("bf16", "smoke", base, proof["gpu"], out)
    oracle = sglang_runtime(trial.experiment, study)
    try:
        replay = oracle_check(
            controls,
            oracle,
            {r["prompt_id"]: r for r in ordered_tasks()},
            policy_deltas={c: 0.0 for c in CASES},
        )
    finally:
        oracle.close()
    write_json(out / "batch-smoke.json", replay)
    result = {}
    for repeat, order in (("forward", CASES), ("reverse", tuple(reversed(CASES)))):
        by_case = {}
        for case in order:
            rows = measure(case, repeat)
            totals = json.loads((out / repeat / case / "groups.json").read_text())
            sec = sum(g["elapsed_s"] for g in totals)
            tokens = sum(len(r["token_ids"]) for r in rows)
            by_case[case] = dict(
                seconds=sec,
                tokens=tokens,
                tokens_per_second=tokens / sec,
                requests_per_second=len(rows) / sec,
            )
        result[repeat] = by_case
    write_json(out / "summary.json", result)


if __name__ == "__main__":
    main()
