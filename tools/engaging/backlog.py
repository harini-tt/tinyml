"""Compare single-request hierarchy latency with the time to drain a fixed backlog under stock batching."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from time import perf_counter
from uuid import uuid4

from data import format_prompt, grade, read_jsonl, write_json, write_jsonl
from sglang_engine import launch
from sglang_engine.client import fill_request
from sglang_engine.runtime import SGLangRuntime, sglang_runtime
from tools.engaging.variant_oracle import check_variants
from tools.engaging.development import invoke
from tools.engaging_bench import configuration, digest, identity, monitor_gpu, panel

CASES = ("dflash-2", "w8-hier", "dflash-4", "q276-hier", "dflash-8", "dflash-1")


W8_CASES = ("w8-direct-2", "w8-early-hier", "w8-direct-4", "w8-direct-1", "w8-direct-8")


def ordered_tasks(held_out=False):
    by = {}
    for p in panel("confirmation" if held_out else "timing"):
        by.setdefault(p["dataset"], []).append(p)
    if held_out:
        if {k: len(v) for k, v in by.items()} != {"gsm8k": 128, "mbpp": 128}:
            raise ValueError("Incomplete confirmation manifest")
        def rank(p):
            return hashlib.sha256(("backlog-v1/" + p["prompt_id"]).encode()).digest()
        return [p for pair in zip(*(sorted(by[d], key=rank)[:32] for d in ("gsm8k", "mbpp")), strict=True) for p in pair]
    rng = random.Random(22701)
    for seq in by.values():
        rng.shuffle(seq)
    if sorted(map(len, by.values())) != [16, 16]:
        raise ValueError("Expected the balanced 32-prompt calibration set")
    return [v for pair in zip(by["gsm8k"], by["humaneval"], strict=True) for v in pair]


def start_engine(case, replica, gpu, dest, *, hier_concurrency=1, fixed_rounds=None, lane_trace=None):
    import sglang
    from sglang.srt.server_args import prepare_server_args

    is_w8_direct = case.startswith("w8-direct-")
    method = "hier-exact" if case.endswith("-hier") else "dflash"
    batch = int(case.rsplit("-", 1)[1]) if method == "dflash" else hier_concurrency
    study, trial = configuration(method, "smoke-fast", replica, gpu, dest)
    if is_w8_direct:
        study["sglang"]["extra_env"]["TINYML_HIER_MODE"] = "draft-w8"
    if case == "w8-early-hier":
        from tools.engaging_pilot import POLICIES
        study["sglang"]["extra_env"].update(POLICIES["cumulative-risk"])
    if fixed_rounds is not None:
        if method != "hier-exact" or case == "w8-early-hier":
            raise ValueError("Fixed batched rounds require the fixed exact hierarchy")
        env = study["sglang"]["extra_env"]
        env["TINYML_BATCHED_HIER_ROUNDS"] = str(fixed_rounds)
        if lane_trace is not None:
            env["TINYML_HIER_TRACE"] = str(lane_trace)
    rt = SGLangRuntime(trial.experiment, study)
    spec = rt._server_spec("target_drafted" if method == "dflash" else "inner", 16)
    argv = launch.argv(spec)
    argv[argv.index("--max-running-requests") + 1] = str(batch)
    os.environ.update(launch.environment(spec))
    effective = prepare_server_args(argv)
    if effective.max_running_requests != batch:
        raise ValueError("Incorrect native concurrency")
    if case in W8_CASES:
        from tools.engaging_pilot import POLICIES
        if effective.disable_overlap_schedule != (method == "hier-exact"):
            raise ValueError("Scheduler differs from the matched single-request control")
        if method == "hier-exact" and any(os.environ.get(k) != v for k, v in POLICIES["cumulative-risk"].items()):
            raise ValueError("Missing early BF16 verification policy")
        write_json(dest / "effective.json", dict(batch=batch, overlap=not effective.disable_overlap_schedule,
            context=effective.context_length, mode=os.environ["TINYML_HIER_MODE"],
            policy={k:os.environ.get(k) for k in POLICIES["cumulative-risk"]}))
    engine = sglang.Engine(server_args=effective)
    return rt, engine, batch


def execute_case(case, stage, replica, gpu, dest, *, hier_concurrency=1, fixed_rounds=None, lane_trace=None):
    rt, engine, batch = start_engine(case, replica, gpu, dest, hier_concurrency=hier_concurrency,
                                     fixed_rounds=fixed_rounds, lane_trace=lane_trace)
    eos = rt.eos_token_ids
    tasks = ordered_tasks(stage.startswith("confirm-"))
    if stage == "guard":
        caps = (64, 48, 1, 2, 32, 40, 16, 24)
        if os.environ.get("TINYML_TEAM_BATCH_GRID") == "1" and batch == 8:
            # A one-token request exits during prefill. All eight requests must
            # reach the first verifier call to exercise eight physical lanes.
            caps = (64, 48, 8, 2, 32, 40, 16, 24)
        tasks = [
            dict(p, max_new_tokens=n)
            for p, n in zip(tasks[:8], caps, strict=True)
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
                    text = rt.decode(ids)
                    rows.append(
                        dict(
                            # Every member was submitted at the start of this group and returned by the batch API together.
                            latency_s=elapsed, latency_source="client_batch_return", completion=text, correct=grade(p, text),
                            status="ok", backend={"synthetic": False}, completion_tokens=len(ids), request_ids=[meta["id"]],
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


def smallest_w8_batch(results):
    for batch in (2, 4, 8):
        if all(rows["w8-early-hier"]["seconds"] / rows[f"w8-direct-{batch}"]["seconds"] >= 1.1
               for rows in (results["forward"], results["reverse"])):
            return batch
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--variant", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worker", nargs=2)
    p.add_argument("--matched-w8", action="store_true")
    p.add_argument("--grade", type=Path)
    args = p.parse_args()
    out, base, variant = args.out.resolve(), args.base.resolve(), args.variant.resolve()
    cases = W8_CASES if args.matched_w8 else CASES
    if args.grade:
        from tools.engaging_grade import publish_grades
        summary = json.loads((out / "summary.json").read_text())
        files = {stage + "-" + m: out / stage / m / "records.jsonl"
                 for stage, values in summary.items() if stage.startswith("confirm-") for m in values}
        if files:
            ids = [p["prompt_id"] for p in ordered_tasks(True)]
            def scores(tables):
                return {case: {d:sum(row["correct"] for row in rows if row["dataset"] == d) for d in ("gsm8k", "mbpp")}
                        for case, rows in tables.items()}
            publish_grades(args.grade.resolve(strict=True), out, "confirmation", files, scores, task_ids=ids)
        return
    if args.worker:
        case, stage = args.worker
        proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
        if proof["job"] != os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Wrong worker allocation")
        os.environ["TINYML_GPU_UUID"] = proof["uuid"]
        execute_case(case, stage, variant if case.endswith("-hier") and case.startswith("w8-") else base, proof["gpu"], out / stage / case)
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
            order=cases,
            repeat_order=list(reversed(cases)),
            held_out_ids=[p["prompt_id"] for p in ordered_tasks(True)] if args.matched_w8 else [],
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
                *(["--matched-w8"] if args.matched_w8 else []),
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
        if args.matched_w8:
            projected = case.startswith("w8-direct-")
            active = "tinyml draft W8 ready" in text and any(msg in text for msg in
                      ("tinyml draft W8 graph sampler installed", "tinyml draft W8 eager sampler used"))
            if projected != active:
                raise ValueError("Draft projection failed native activation check")
        return read_jsonl(dest / "records.jsonl")

    controls = {case: measure(case, "guard") for case in cases}
    study, trial = configuration("bf16", "smoke", base, proof["gpu"], out)
    oracle = sglang_runtime(trial.experiment, study)
    try:
        replay = check_variants(
            controls,
            oracle,
            {r["prompt_id"]: r for r in ordered_tasks()},
            {c: "hier-exact" if c.endswith("-hier") else "dflash" for c in cases},
        )
    finally:
        oracle.close()
    write_json(out / "batch-smoke.json", replay)
    result = {}
    def measure_order(repeat, order):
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
    measure_order("forward", cases)
    measure_order("reverse", reversed(cases))
    if args.matched_w8:
        batch = smallest_w8_batch(result)
        write_json(out / "selection.json", dict(batch=batch, development=result))
        if batch is not None:
            promoted = ("w8-direct-1", "w8-early-hier", f"w8-direct-{batch}")
            measure_order("confirm-forward", promoted)
            measure_order("confirm-reverse", reversed(promoted))
    write_json(out / "summary.json", result)


if __name__ == "__main__":
    main()
