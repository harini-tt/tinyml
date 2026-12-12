"""Rebuild matched math/code calibration additions using the existing q276 generations."""

import argparse
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from benchmarks.datasets import format_prompt
from steve.utils import read_jsonl, write_json, write_jsonl
from benchmarks.evaluate import run
from sglang_engine import CHECKPOINTS
from sglang_engine.prepare import replica_plan, rollouts_from_records, run_replica
from tools.engaging_bench import MAN, MODEL, check_records, configuration, digest, oracle_check, panel
from tools.engaging_replica import check_packed_weights, quant_smoke, require_gpu


def design(encode):
    parent = read_jsonl(MAN / "quantcal.jsonl")
    larger = read_jsonl(MAN / "quantcal2.jsonl")
    parent_ids = [r["prompt_id"] for r in parent]
    source = {r["prompt_id"]: r for r in larger}
    if len(parent) != 276 or len(source) != len(larger) or len(larger) != 1044:
        raise ValueError("Unexpected calibration source or duplicate IDs")
    if any(source[p["prompt_id"]] != p for p in parent):
        raise ValueError("Parent calibration inputs differ")
    held = {
        r["prompt_id"]
        for name in ("calibration", "evaluation", "confirmation")
        for r in read_jsonl(MAN / f"{name}.jsonl")
    }
    if source.keys() & held:
        raise ValueError("Calibration would use evaluation or development prompts")
    lengths = {k: len(encode(row)) for k, row in source.items()}
    excluded = {k: v for k, v in lengths.items() if v >= 1024}
    if excluded != {"mbpp/493": 1788}:
        raise ValueError(f"Unexpected out-of-budget set {excluded}")
    extras = sorted(set(source) - set(parent_ids) - set(excluded))
    math = [k for k in extras if k.startswith("gsm8k/")]
    code = [k for k in extras if k.startswith("mbpp/")]
    if (len(math), len(code)) != (512, 255):
        raise ValueError("Unexpected math/code addition sizes")
    math255 = set(random.Random("tinyml-quantcal-math255-v1").sample(math, 255))
    random.Random("tinyml-quantcal-addition-order-v1").shuffle(extras)
    factors = {
        "q531-math": math255,
        "q531-code": set(code),
        "q786-mixed": math255 | set(code),
        "q1043": set(extras),
    }
    ids = {name: parent_ids + [k for k in extras if k in chosen] for name, chosen in factors.items()}
    return source, dict(
        parent=parent_ids,
        added=extras,
        factors=ids,
        excluded=excluded,
        prompt_lengths=lengths,
        manifests={
            s: digest(MAN / f"{s}.jsonl")
            for s in ("quantcal", "quantcal2", "calibration", "evaluation", "confirmation")
        },
        rule="Preserve the shared q276 prefix. Add 255 seeded math, 255 eligible MBPP, both, or all 767 eligible additions.",
    )


def checked_rows(records, rows, prefixes):
    ids = [r["prompt_id"] for r in rows]
    check_records(records, ids)
    for r in records:
        count = len(prefixes[r["prompt_id"]])
        if r["prompt_tokens"] != count or r["generation_budget"] != 1024 - count:
            raise ValueError(f"Calibration record has an incorrect prefix or cap at {r['prompt_id']}")
    tokens = rollouts_from_records(records, rows, lambda p: prefixes[p["prompt_id"]], MODEL)
    if [r["prompt_id"] for r in tokens] != ids:
        raise ValueError("Missing or reordered BF16 completions")
    return tokens


def tokenizer(path=None):
    from transformers import AutoTokenizer

    key = "Qwen/Qwen3-8B"
    tok = AutoTokenizer.from_pretrained(path or key, revision=CHECKPOINTS[key], local_files_only=True)
    return lambda r: tok.apply_chat_template(
        [{"role": "user", "content": format_prompt(r)}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def make_inputs(state, token_path=None, expected=None):
    encode = tokenizer(token_path)
    source, lock = design(encode)
    if expected and lock != json.loads(expected.read_text()):
        raise ValueError("Live tokenizer or manifests differ from the prespecified mix")
    parent = read_jsonl(state / "q276-rebuild/q276-tokens.jsonl")
    if [r["prompt_id"] for r in parent] != lock["parent"] or any(
        r["prompt_ids"] != encode(source[r["prompt_id"]]) for r in parent
    ):
        raise ValueError("Seed rollouts differ from the target and original manifest")
    if (
        digest(state / "q276-rebuild/q276-tokens.jsonl")
        != "0350ee95298cd9b3f7118f1923e9a2cf52ba0729dd8f2fbe36e3dec5c463a170"
    ):
        raise ValueError("Base token corpus differs from the validated Engaging replication")
    return source, lock, parent, encode


def rollout(state, dest, expected):
    import torch
    from sglang_engine.runtime import sglang_runtime

    require_gpu()
    if torch.cuda.get_device_name() != "NVIDIA L40S":
        raise ValueError("Use L40S BF16 for added rollouts as in the base corpus")
    dest.mkdir(parents=True, exist_ok=True)
    source, lock, parent, encode = make_inputs(state, expected=expected)
    attempt = dest / f"bf16-{os.environ['SLURM_JOB_ID']}-{os.environ.get('SLURM_RESTART_COUNT', '0')}"
    attempt.mkdir()
    study, trial = configuration("bf16", "smoke", None, torch.cuda.get_device_name(), attempt)
    sm = panel("smoke")
    counts = run([trial], sm, study, "sglang", str(attempt / "smoke"))
    if counts != {"ok": 6, "error": 0, "unsupported": 0}:
        raise ValueError("BF16 smoke generation failed")
    records = read_jsonl(attempt / "smoke/records.jsonl")
    check_records(records, [r["prompt_id"] for r in sm])
    oracle = sglang_runtime(trial.experiment, study)
    try:
        proof = oracle_check({"bf16": records}, oracle, {r["prompt_id"]: r for r in sm})
    finally:
        oracle.close()
    write_json(attempt / "bf16-smoke-passed.json", proof)
    study.update(max_new_tokens=1024, per_prompt_budget=False)
    all_tokens = {r["prompt_id"]: r for r in parent}
    for start in range(0, len(lock["added"]), 128):
        ids = lock["added"][start : start + 128]
        rows = [source[k] for k in ids]
        prefixes = {r["prompt_id"]: encode(r) for r in rows}
        tokenfile = dest / f"added-{start:04d}.jsonl"
        if tokenfile.exists():
            # Use only finished chunks with matching IDs, source texts and content hash.
            meta = json.loads(tokenfile.with_suffix(".json").read_text())
            if meta["sha256"] != digest(tokenfile) or meta["plan_sha256"] != digest(expected):
                raise ValueError("Reusable chunk differs from its validated source")
            tokens = read_jsonl(tokenfile)
        else:
            folder = attempt / f"chunk-{start:04d}"
            counts = run([trial], rows, study, "sglang", str(folder))
            if counts != {"ok": len(rows), "error": 0, "unsupported": 0}:
                raise ValueError(f"BF16 chunk failed: {counts}")
            tokens = checked_rows(read_jsonl(folder / "records.jsonl"), rows, prefixes)
            with TemporaryDirectory(dir=dest) as tmp:
                path = Path(tmp) / "tokens.jsonl"
                write_jsonl(path, tokens)
                info = dict(
                    job=os.environ["SLURM_JOB_ID"],
                    sha256=digest(path),
                    plan_sha256=digest(expected),
                    source_records_sha256=digest(folder / "records.jsonl"),
                )
                meta = tokenfile.with_suffix(".json")
                # The token file is the commit marker. A retry may replace a lone metadata file.
                meta_tmp = Path(tmp) / "meta.json"
                write_json(meta_tmp, info)
                meta_tmp.replace(meta)
                path.replace(tokenfile)
        if [r["prompt_id"] for r in tokens] != ids or any(
            r["prompt_ids"] != prefixes[r["prompt_id"]]
            or not 0 < len(r["completion_ids"]) <= 1024 - len(r["prompt_ids"])
            for r in tokens
        ):
            raise ValueError("Invalid chunk")
        all_tokens.update({r["prompt_id"]: r for r in tokens})
    summaries = {}
    for name, ids in lock["factors"].items():
        chosen = [all_tokens[k] for k in ids]
        path = dest / f"{name}.jsonl"
        if path.exists():
            if read_jsonl(path) != chosen:
                raise ValueError("Existing corpus differs")
        else:
            write_jsonl(path, chosen)
        summaries[name] = dict(
            sequences=len(ids),
            input_tokens=sum(len(r["prompt_ids"]) for r in chosen),
            completion_tokens=sum(len(r["completion_ids"]) for r in chosen),
            sha256=digest(path),
        )
    write_json(dest / "corpora-ready.json", summaries)


def pack(dest, factor, expected):
    require_gpu()
    lock = json.loads(expected.read_text())
    corpus = dest / f"{factor}.jsonl"
    proof = json.loads((dest / "corpora-ready.json").read_text())[factor]
    ids = lock["factors"][factor]
    if digest(corpus) != proof["sha256"] or [r["prompt_id"] for r in read_jsonl(corpus)] != ids:
        raise ValueError("Unvalidated quantization corpus")
    # Each pack must pass the two-layer GPTQ and fused-layout fixture on its own GPU.
    parent = dest / "checkpoints"
    parent.mkdir(exist_ok=True)
    key = "Qwen/Qwen3-8B"
    with TemporaryDirectory(dir=parent) as tmp:
        staging = Path(tmp)
        quant_smoke(staging)
        plan = replica_plan(
            {"target": key, "revision": CHECKPOINTS[key]},
            MODEL,
            "nvfp4",
            staging,
            calibration=str(corpus),
            nvfp4_activations="bf16",
            algorithm="gptq",
            tag=factor,
            samples=len(ids),
            max_seq_length=1024,
        )
        directory = Path(plan.output)
        directory.mkdir()
        run_replica(plan)
        meta = json.loads((directory / "sglang_engine_prepare.json").read_text())
        if (
            meta["calibration_prompt_ids"] != ids
            or meta["calibration_file_sha256"] != proof["sha256"]
            or meta["calibration_sequences"] != len(ids)
        ):
            raise ValueError("Packing did not consume the prespecified corpus")
        write_json(directory / "layout.json", check_packed_weights(directory))
        write_json(directory / "fixture.json", json.loads((staging / "quant-smoke-passed.json").read_text()))
        directory.rename(parent / factor)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("plan", "rollout", "pack"))
    p.add_argument("--state", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokenizer")
    p.add_argument("--lock", type=Path)
    p.add_argument("--factor", choices=("q531-math", "q531-code", "q786-mixed", "q1043"))
    args = p.parse_args()
    if args.command == "plan":
        _, lock = design(tokenizer(args.tokenizer))
        write_json(args.out, lock)
    elif args.command == "rollout":
        if not args.state or not args.lock:
            p.error("rollout needs --state and --lock")
        rollout(args.state.resolve(), args.out.resolve(), args.lock.resolve())
    else:
        if not args.lock or not args.factor:
            p.error("pack needs --factor and --lock")
        pack(args.out.resolve(), args.factor, args.lock.resolve())


if __name__ == "__main__":
    main()
