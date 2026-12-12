"""Measure single-stream prompt length and radix reuse under matched direct and hierarchical decoding."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median
from time import perf_counter

from benchmarks.datasets import format_prompt
from steve.utils import read_jsonl, write_json, write_jsonl
from sglang_engine import launch
from sglang_engine.client import fill_request, parse_fill, parse_score, score_request
from sglang_engine.runtime import SGLangRuntime
from tools.engaging.development import invoke
from tools.engaging_bench import MAN, configuration, digest, identity
from tools.engaging_stats import comparison

LENGTHS = (0, 1024, 4096)
METHODS = ("dflash", "hier-exact")
CACHE = ("cold", "primed")
CAP = 96


def prefixes(rt, task):
    query = format_prompt(task)
    unmodified = tuple(rt.encode(query, False))
    rng = random.Random("tinyml-context-v1/" + task["prompt_id"])
    archive = "".join(
        f"Archive entry {i}. Cabinet {rng.randrange(100)} contains {rng.randrange(1000)} sheets.\n"
        for i in range(512)
    )
    archive_ids = rt.tokenizer.encode(archive, add_special_tokens=False)
    marker = "<|fim_pad|>"
    mark = rt.tokenizer.convert_tokens_to_ids(marker)
    template = tuple(
        rt.encode(
            "The following are unrelated archival notes.\n"
            + marker
            + "\nEnd of archival notes. Answer the following request.\n"
            + query,
            False,
        )
    )
    if template.count(mark) != 1:
        raise ValueError("Prompt construction requires a unique tokenizer splice marker")
    index = template.index(mark)
    result = {0: unmodified}
    for n in LENGTHS[1:]:
        take = n - len(template) + 1
        if not 0 < take <= len(archive_ids):
            raise ValueError("Archival context does not fit chosen length")
        result[n] = template[:index] + tuple(archive_ids[:take]) + template[index + 1 :]
        if len(result[n]) != n or mark in result[n]:
            raise ValueError("Wrong length or marker leaked into finished input")
    return result


def scenario(method, rep, gpu, dest, max_cap=CAP):
    study, trial = configuration(method, "smoke-fast", rep, gpu, dest)
    study.update(max_seq_len=max(4608, 4096 + max_cap), max_new_tokens=max_cap)
    for flags in study["sglang"]["extra_args"].values():
        if "--context-length" in flags:
            i = flags.index("--context-length")
            del flags[i : i + 2]
    return SGLangRuntime(trial.experiment, study)


def server(rt, role, max_cap=CAP):
    import sglang
    from sglang.srt.server_args import prepare_server_args

    spec = rt._server_spec(role, 16 if role != "target" else None)
    argv = launch.argv(spec)
    if (
        argv.count("--context-length") != 1
        or int(argv[argv.index("--context-length") + 1]) < 4096 + max_cap + 64
    ):
        raise ValueError("Insufficient or ambiguous server context")
    os.environ.update(launch.environment(spec))
    return sglang.Engine(server_args=prepare_server_args(argv))


def input_hash(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def tasks(guard):
    all_rows = read_jsonl(MAN / "calibration.jsonl")
    if not guard:
        return all_rows
    return [next(p for p in all_rows if p["dataset"] == ds) for ds in ("gsm8k", "humaneval")]


def sample(case, stage, args):
    out = args.out / stage / case
    proof = json.loads((args.out / "gpu-smoke-passed.json").read_text())["identity"]
    if proof["job"] != os.environ["SLURM_JOB_ID"]:
        raise ValueError("Wrong GPU allocation")
    if stage != "guard" and not (args.out / "long-smoke.json").is_file():
        raise ValueError("Missing long-prompt guard")
    rt = scenario(case, args.replica, proof["gpu"], out, max(args.caps))
    plan = []
    for p in tasks(stage == "guard"):
        for length, hist in prefixes(rt, p).items():
            for cache in CACHE:
                for cap in ((8,) if stage == "guard" else args.caps):
                    plan.append((p, length, hist, cache, cap))
    random.Random("engaging-context-order/" + stage).shuffle(plan)
    eng = server(rt, "inner" if case == "hier-exact" else "target_drafted", max(args.caps))
    rows = []
    try:
        warm = tuple(rt.encode("Write a short explanation of dew on grass.", False))
        eng.generate(**fill_request(warm, 32, rt.eos_token_ids))
        for p, length, hist, cache, cap in plan:
            eng.flush_cache()
            shared = 0
            if cache == "primed":
                shared = len(hist) * 3 // 4
                sibling_tail = rt.tokenizer.encode(
                    " An unrelated prompt ends here.", add_special_tokens=False
                )
                if sibling_tail[0] == hist[shared]:
                    sibling_tail = rt.tokenizer.encode(" Zebra.", add_special_tokens=False)
                if sibling_tail[0] == hist[shared]:
                    raise ValueError("Priming request extended the shared prefix")
                eng.generate(**fill_request(hist[:shared] + tuple(sibling_tail), 1, rt.eos_token_ids))
            req = fill_request(hist, cap, rt.eos_token_ids)
            start = perf_counter()
            response = eng.generate(**req)
            elapsed = perf_counter() - start
            result = parse_fill(response, rt.eos_token_ids)
            ids = result.tokens
            if (
                not 0 < len(ids) <= cap
                or bool(set(ids[:-1]) & rt.eos_token_ids)
                or (len(ids) < cap and ids[-1] not in rt.eos_token_ids)
            ):
                raise ValueError("Invalid continuation length or stopping")
            if result.cached_tokens is None or not 0 <= result.cached_tokens <= shared:
                raise ValueError(f"Unexpected reused prefix {result.cached_tokens}, allowed 0..{shared}")
            if not result.first_token_s or result.first_token_s > elapsed + 0.01:
                raise ValueError("Missing or impossible server time to first token")
            rows.append(
                dict(
                    prompt_id=p["prompt_id"],
                    dataset=p["dataset"],
                    length=length,
                    cache=cache,
                    input_sha256=input_hash(hist),
                    prompt_tokens=len(hist),
                    intended_shared=shared,
                    cached_tokens=result.cached_tokens,
                    token_ids=list(ids),
                    completion_tokens=len(ids),
                    latency_s=elapsed,
                    ttft_s=result.first_token_s,
                    rounds=result.rounds,
                    correct=None,
                    status="ok",
                    cap_hit=len(ids) == cap,
                    generation_budget=cap,
                    request_id=result.request_id,
                )
            )
    finally:
        eng.shutdown()
        rt.close()
    write_jsonl(out / "records.jsonl", rows)


def guard(args):
    proof = json.loads((args.out / "gpu-smoke-passed.json").read_text())["identity"]
    rt = scenario("bf16", args.replica, proof["gpu"], args.out, max(args.caps))
    lookup = {(p["prompt_id"], k): v for p in tasks(True) for k, v in prefixes(rt, p).items()}
    eng = server(rt, "target", max(args.caps))
    results = []
    try:
        for m in METHODS:
            rows = read_jsonl(args.out / "guard" / m / "records.jsonl")
            if len({(r["prompt_id"], r["length"], r["cache"]) for r in rows}) != 12 or len(rows) != 12:
                raise ValueError("Incomplete contextual smoke")
            for r in rows:
                hist = lookup[r["prompt_id"], r["length"]]
                if input_hash(hist) != r["input_sha256"]:
                    raise ValueError("Smoke input differs")
                ids = tuple(r["token_ids"])
                eng.flush_cache()
                q = score_request(hist, ids, 5)
                score = parse_score(eng.generate(**q), hist, ids)
                gaps = [max(v for _, v in t.top) - t.candidate_logprob for t in score.rows[:-1]]
                results.append(
                    dict(
                        method=m,
                        prompt_id=r["prompt_id"],
                        length=r["length"],
                        cache=r["cache"],
                        cached_tokens=r["cached_tokens"],
                        tokens=len(ids),
                        gaps=gaps,
                    )
                )
    finally:
        eng.shutdown()
        rt.close()
    write_json(args.out / "guard-replay.json", results)
    if any(any(not -1e-4 <= x <= 0.2501 for x in r["gaps"]) for r in results):
        raise ValueError(
            "Long-prompt exact smoke exceeded BF16 comparison tolerance; see guard-replay.json"
        )
    write_json(
        args.out / "long-smoke.json",
        dict(
            rows=len(results),
            tokens=sum(r["tokens"] for r in results),
            max_gap=max(max(r["gaps"]) for r in results),
            proof=digest(args.out / "guard-replay.json"),
        ),
    )


def summarize(folder, cap=CAP):
    tables = {m: read_jsonl(folder / m / "records.jsonl") for m in METHODS}
    result = {}
    for length in LENGTHS:
        for cache in CACHE:
            groups = [
                [r for r in tables[m] if r["length"] == length and r["cache"] == cache and r["generation_budget"] == cap] for m in METHODS
            ]
            ids = [{r["prompt_id"]: r["input_sha256"] for r in rows} for rows in groups]
            if ids[0] != ids[1] or len(ids[0]) != 32 or any(len(g) != 32 for g in groups):
                raise ValueError("Incomplete matched contextual measurements")
            tt = [[dict(r, latency_s=r["ttft_s"]) for r in group] for group in groups]
            key = f"{length or 'natural'}-{cache}"
            result[key] = dict(
                paired=comparison(*groups),
                ttft=comparison(*tt)["all"]["completion_time_speedup"],
                by_method={
                    m: dict(
                        median_prompt=median(r["prompt_tokens"] for r in rows),
                        median_cached=median(r["cached_tokens"] for r in rows),
                        mean_ttft_ms=1000 * sum(r["ttft_s"] for r in rows) / len(rows),
                        mean_completion_ms=1000 * sum(r["latency_s"] for r in rows) / len(rows),
                    )
                    for m, rows in zip(METHODS, groups)
                },
            )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replica", type=Path, required=True)
    p.add_argument("--worker", nargs=2)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--caps", type=int, nargs="+", choices=(96, 512), default=[CAP])
    args = p.parse_args()
    if len(args.caps) != len(set(args.caps)):
        p.error("Duplicate output cap")
    if args.worker:
        sample(*args.worker, args)
        return
    if args.verify:
        guard(args)
        return
    out = args.out
    out.mkdir(parents=True)
    invoke(
        ["tools.engaging_bench", "smoke", "--replica", str(args.replica), "--out", str(out)],
        out / "decoder.log",
    )
    proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
    if identity(args.replica) != proof:
        raise ValueError("Changed allocation")
    out_args = ["tools.engaging.context_sweep", "--out", str(out), "--replica", str(args.replica), "--caps", *(str(c) for c in args.caps)]
    write_json(
        out / "design.json",
        dict(
            lengths=["native", 1024, 4096],
            cached_prefix_fraction=0.75,
            caps=args.caps,
            calibration=digest(MAN / "calibration.jsonl"),
            script_sha256=digest(Path(__file__)),
            measurement="batch one; cold cache or separate untimed sibling request with 75% shared IDs; mean wall completion and mean server TTFT",
            synthetic_context="deterministic unrelated archival notes inserted before the original questions",
        ),
    )
    runs = {}
    for stage in ("guard", "forward", "reverse"):
        for m in METHODS if stage != "reverse" else reversed(METHODS):
            dest = out / stage / m
            dest.mkdir(parents=True)
            invoke([*out_args, "--worker", m, stage], dest / "run.log")
            activated = any(
                " constructed over " in l and "(mode=hier)" in l
                for l in (dest / "run.log").read_text().splitlines()
            )
            if activated != (m == "hier-exact"):
                raise ValueError("Unexpected hierarchy activation")
        if stage == "guard":
            invoke([*out_args, "--verify"], out / "guard-oracle.log")
        else:
            if args.caps == [CAP]:
                runs[stage] = summarize(out / stage, CAP)
            else:
                runs[stage] = {str(cap): summarize(out / stage, cap) for cap in args.caps}
    filename = "context-results.json" if args.caps == [CAP] else "context-cap-results.json"
    write_json(out / filename, runs)


if __name__ == "__main__":
    main()
