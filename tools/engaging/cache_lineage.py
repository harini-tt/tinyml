"""Isolate cache hit length and previous prefill length with identical target requests."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from benchmarks.datasets import format_prompt
from steve.utils import read_jsonl, write_json, write_jsonl
from sglang_engine.client import fill_request, parse_fill
from tools.engaging.cold_request import cold_generate
from tools.engaging.development import invoke
from tools.engaging_bench import (
    check_records,
    configuration,
    digest,
    identity,
    oracle_check,
    panel,
)


def select_controls(flags, rows):
    by_id = {r["prompt_id"]: r for r in rows}
    selected = set(flags)
    pairs = {}
    for key in sorted(flags):
        r = by_id[key]
        candidates = [
            x
            for x in rows
            if x["dataset"] == r["dataset"] and x["prompt_id"] not in selected
        ]

        def distance(x):
            tie = hashlib.sha256(
                ("cache-controls-v1/" + key + "/" + x["prompt_id"]).encode()
            ).digest()
            return abs(x["prompt_tokens"] - r["prompt_tokens"]), tie

        other = min(candidates, key=distance)["prompt_id"]
        selected.add(other)
        pairs[key] = other
    return pairs


def priming_tokens(prefix, hit, extra):
    if not 0 < hit < len(prefix) or extra <= 0:
        raise ValueError("Invalid prefix intervention")
    separator = 42 if prefix[hit] != 42 else 43
    return tuple(prefix[:hit]) + (separator,) + (44,) * (extra - 1)


def treatments(counts):
    return [(0, 0)] + [(h, n) for h in sorted(set(counts)) if h > 0 for n in (32, 512)]


def design(source):
    read = lambda p: json.loads(p.read_text())
    doc = read(source / "trace-order.json")
    rows = {
        s: read_jsonl(source / s / "method/records.jsonl")
        for s in ("full-fast", "subset-fast")
    }
    check_records(rows["full-fast"], [r["prompt_id"] for r in panel("evaluation")])
    flags = {e["prompt_id"]: e["position"] for e in doc["full-fast"]["events"]}
    check_records(rows["subset-fast"], list(flags))
    for arm, tab in rows.items():
        if digest(source / arm / "method/records.jsonl") != doc[arm]["raw_sha256"]:
            raise ValueError("Trace-order outputs changed")
    by = {s: {r["prompt_id"]: r for r in tab} for s, tab in rows.items()}
    controls = select_controls(flags, rows["full-fast"])
    tasks = []
    for f, c in controls.items():
        counts = tuple(
            by[s][f]["prompt_tokens"]
            - by[s][f]["counters"]["inner_recomputed_positions"]
            for s in ("full-fast", "subset-fast")
        )
        for key in (f, c):
            r = by["full-fast"][key]
            if min(counts) < 0 or max(counts) >= r["prompt_tokens"]:
                raise ValueError(
                    "Matched control cannot support the observed cache length"
                )
            tasks.append(
                dict(
                    prompt_id=key,
                    matched_flag=f,
                    selected=key == f,
                    position=flags[f] if key == f else None,
                    full_and_subset_hits=counts,
                    generation_budget=r["generation_budget"],
                )
            )
    return tasks, by


def score_results(rows, tasks, source):
    table = {
        (r["prompt_id"], r["hit"], r["previous_suffix"], r["order"]): r for r in rows
    }
    if len(table) != len(rows) or len({r["request_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated intervention or target request ID")
    result = []
    for spec in tasks:
        pid = spec["prompt_id"]
        for hit, n in treatments(spec["full_and_subset_hits"]):
            a, b = [table.pop((pid, hit, n, order)) for order in ("forward", "reverse")]
            if (
                any(
                    r["observed_hit"] != hit
                    or r["generation_budget"] != spec["generation_budget"]
                    for r in (a, b)
                )
                or a["input_sha256"] != b["input_sha256"]
            ):
                raise ValueError("Unmatched cache intervention")
            r = dict(
                prompt_id=pid,
                selected=spec["selected"],
                hit=hit,
                previous_suffix=n,
                order_repeat=a["token_ids"] == b["token_ids"],
                source_match={},
            )
            for arm, original in source.items():
                if pid not in original:
                    continue
                orig = original[pid]["token_ids"]
                r["source_match"][arm] = dict(full_output=a["token_ids"] == orig)
                k = spec["position"]
                if k is not None:
                    same = len(a["token_ids"]) > k and a["token_ids"][:k] == orig[:k]
                    r["source_match"][arm].update(
                        same_history=same,
                        token_match=a["token_ids"][k] == orig[k] if same else None,
                    )
            result.append(r)
    if table:
        raise ValueError("Unexpected target requests")
    return result


def native(args, gate):
    import sglang
    from sglang.srt.server_args import prepare_server_args
    from sglang_engine import launch
    from sglang_engine.runtime import SGLangRuntime

    proof = json.loads((args.out / "gpu-smoke-passed.json").read_text())["identity"]
    if proof["job"] != os.environ["SLURM_JOB_ID"]:
        raise ValueError("Different GPU allocation")
    tasks, _ = design(args.source)
    ps = {r["prompt_id"]: r for r in panel("smoke" if gate else "evaluation")}
    if gate:
        targets = [
            next(p for p in ps.values() if p["dataset"] == d)
            for d in ("gsm8k", "humaneval")
        ]
        tasks = [
            dict(
                prompt_id=p["prompt_id"],
                generation_budget=8,
                full_and_subset_hits=(3, 8),
            )
            for p in targets
        ]
    elif not (args.out / "priming-smoke.json").is_file():
        raise ValueError("Missing cache-specific smoke")
    study, trial = configuration(
        "hier-exact", "evaluation", args.replica, proof["gpu"], args.out
    )
    rt = SGLangRuntime(trial.experiment, study)
    ss = rt._server_spec("inner", 16)
    os.environ.update(launch.environment(ss))
    engine = sglang.Engine(server_args=prepare_server_args(launch.argv(ss)))
    planned = [
        (spec, h, n)
        for spec in tasks
        for h, n in treatments(spec["full_and_subset_hits"])
    ]
    orders = (
        [("forward", planned)]
        if gate
        else [("forward", planned), ("reverse", reversed(planned))]
    )
    observations = []
    try:
        for order, plan in orders:
            for spec, hit, n in plan:
                pid = spec["prompt_id"]
                cap = spec["generation_budget"]
                prefix = tuple(rt.encode(format_prompt(ps[pid]), False))
                q = fill_request(prefix, cap, rt.eos_token_ids)
                primer = None
                if hit:
                    ids = priming_tokens(prefix, hit, n)
                    primed, _, retries = cold_generate(
                        engine, fill_request(ids, 1, rt.eos_token_ids)
                    )
                    p = parse_fill(primed, rt.eos_token_ids)
                    primer = dict(
                        id=p.request_id,
                        hit=p.cached_tokens,
                        input_tokens=len(ids),
                        retries=retries,
                    )
                    response = engine.generate(**q)
                else:
                    response, _, _ = cold_generate(engine, q)
                a = parse_fill(response, rt.eos_token_ids)
                if (
                    a.cached_tokens != hit
                    or not a.request_id
                    or not 0 < len(a.tokens) <= cap
                    or any(t in rt.eos_token_ids for t in a.tokens[:-1])
                    or (len(a.tokens) < cap and a.tokens[-1] not in rt.eos_token_ids)
                ):
                    raise ValueError(
                        f"Cache or termination failed for {pid}, requested hit {hit}, observed {a.cached_tokens}"
                    )
                observations.append(
                    dict(
                        prompt_id=pid,
                        order=order,
                        hit=hit,
                        previous_suffix=n,
                        primer=primer,
                        request_id=a.request_id,
                        token_ids=list(a.tokens),
                        observed_hit=a.cached_tokens,
                        generation_budget=cap,
                        input_sha256=hashlib.sha256(
                            json.dumps(prefix).encode()
                        ).hexdigest(),
                    )
                )
    finally:
        engine.shutdown()
        rt.close()
    write_jsonl(
        args.out / ("guard.jsonl" if gate else "measurements.jsonl"), observations
    )


def main():
    from sglang_engine.runtime import sglang_runtime

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("replica", "source", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--stage", choices=("guard", "panel"))
    a = p.parse_args()
    a.out = a.out.resolve()
    if a.stage:
        native(a, a.stage == "guard")
        return
    a.out.mkdir(parents=True)
    tasks, src = design(a.source)
    invoke(
        [
            "tools.engaging_bench",
            "smoke",
            "--replica",
            str(a.replica),
            "--out",
            str(a.out),
        ],
        a.out / "gate.log",
    )
    proof = identity(a.replica)
    old = json.loads((a.source / "gpu-smoke-passed.json").read_text())["identity"]
    if (
        proof != json.loads((a.out / "gpu-smoke-passed.json").read_text())["identity"]
        or proof["gpu"] != "NVIDIA RTX A6000"
        or any(
            proof[k] != old[k]
            for k in (
                "gpu",
                "model_revisions",
                "replica",
                "torch",
                "cuda",
                "panels",
                "source",
            )
        )
    ):
        raise ValueError("Generation source or hardware differs")
    write_json(
        a.out / "design.json",
        dict(
            job=proof["job"],
            source_sha256=digest(a.source / "trace-order.json"),
            tasks=tasks,
            script=digest(Path(__file__)),
        ),
    )
    argv = [
        "tools.engaging.cache_lineage",
        "--replica",
        str(a.replica),
        "--source",
        str(a.source),
        "--out",
        str(a.out),
        "--stage",
    ]
    invoke(argv + ["guard"], a.out / "cache-guard.log")
    guards = read_jsonl(a.out / "guard.jsonl")
    s, t = configuration("bf16", "smoke", a.replica, proof["gpu"], a.out)
    rt = sglang_runtime(t.experiment, s)
    try:
        result = oracle_check(
            {"hier-exact": guards}, rt, {r["prompt_id"]: r for r in panel("smoke")}
        )
    finally:
        rt.close()
    if len(guards) != 10:
        raise ValueError("Incomplete cache smoke")
    write_json(a.out / "priming-smoke.json", result)
    invoke(argv + ["panel"], a.out / "cache-panel.log")
    write_json(
        a.out / "summary.json",
        score_results(read_jsonl(a.out / "measurements.jsonl"), tasks, src),
    )


if __name__ == "__main__":
    main()
