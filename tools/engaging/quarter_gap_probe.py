"""Diagnose the 4B direct-DFlash quarter-nat guard failure on an L40S."""

import argparse
import json
import os
from pathlib import Path

from data import format_prompt, read_jsonl, write_json
from run import run
from sglang_engine.runtime import sglang_runtime
from tools.engaging_bench import (
    MODEL,
    ReplayGapExceeded,
    check_records,
    configuration,
    identity,
    oracle_check,
    panel,
)


def probe(replica, out):
    out.mkdir(parents=True)
    proof = identity(replica)
    if MODEL != "qwen3_4b" or proof["gpu"] != "NVIDIA L40S":
        raise ValueError("Expected the failed 4B configuration on L40S")
    tasks = panel("smoke")
    key = "HumanEval/126"
    by_id = {r["prompt_id"]: r for r in tasks}
    if key not in by_id:
        raise ValueError("Recorded failing prompt is absent")
    report = {}
    for name in ("stock", "batch-invariant"):
        if name == "batch-invariant":
            os.environ["TINYML_BENCH_4B_INVARIANT"] = "1"
        else:
            os.environ.pop("TINYML_BENCH_4B_INVARIANT", None)
        dest = out / name
        study, trial = configuration(
            "dflash-relaxed", "smoke-fast", replica, proof["gpu"], dest
        )
        study["sglang"]["extra_env"]["TINYML_HIER_DELTA"] = "0.25"
        counts = run([trial], tasks, study, "sglang", str(dest))
        if counts != {"ok": len(tasks), "error": 0, "unsupported": 0}:
            raise ValueError(counts)
        rows = read_jsonl(dest / "records.jsonl")
        check_records(rows, list(by_id))
        scored, trial = configuration("bf16", "smoke", replica, proof["gpu"], dest)
        rt = sglang_runtime(trial.experiment, scored)
        outcome = {}
        try:
            try:
                outcome["guard"] = oracle_check(
                    {name: rows}, rt, by_id, policy_deltas={name: 0.25}
                )[name]
            except ReplayGapExceeded as error:
                outcome["failed_guard"] = str(error)
            tokens = tuple(next(r["token_ids"] for r in rows if r["prompt_id"] == key))
            if len(tokens) <= 19:
                raise ValueError("No recorded token at position 19")
            prefix = rt.encode(format_prompt(by_id[key]), False)
            client = rt.engine(trial.experiment)
            index = 19
            suffix = tokens[index:]
            tests = {
                "full-prefill": (prefix, tokens, index),
                "prefix-plus-one": (prefix + tokens[:index], suffix[:1], 0),
                "prefix-plus-16": (prefix + tokens[:index], suffix[:16], 0),
            }
            for label, (context, candidates, idx) in tests.items():
                row = client.score(context, candidates, 5).rows[idx]
                best, top = max(row.top, key=lambda p: p[1])
                outcome[label] = dict(
                    candidate=tokens[index], best=best, gap=top - row.candidate_logprob
                )
        finally:
            rt.close()
        report[name] = outcome
        write_json(dest / "replay.json", outcome)
    write_json(
        out / "probe.json",
        dict(gpu=proof["gpu"], model=MODEL, job=proof["job"], cases=report),
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replica", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    print(json.dumps(probe(a.replica, a.out), indent=2))
