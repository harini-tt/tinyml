"""Freeze untreated GSM8K/MBPP problems, then test the optimized systems without tuning."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from benchmarks.datasets import format_prompt, numeric_answer
from steve.utils import read_jsonl, write_json, write_jsonl
from benchmarks.evaluate import run, validate_manifest
from tools.engaging_data import RAW, SOURCES, code_problem
from tools.engaging_bench import (
    MAN,
    METHODS,
    check_records,
    configuration,
    digest,
    identity,
    monitor_gpu,
    oracle_check,
    panel,
)
from tools.engaging.development import invoke
from tools.engaging_grade import container_command, evaluate
from tools.engaging_stats import summarize

PRIOR = ("calibration", "evaluation", "confirmation", "quantcal", "quantcal2")
ORDER = (
    "hier-exact",
    "dflash",
    "bf16",
    "replica-dflash",
    "dflash-relaxed",
    "hier-relaxed",
)


def signatures(raw):
    return (
        re.sub(r"\W+", " ", raw["text"].lower()).strip(),
        re.sub(r"\s+", "", raw["code"]),
        tuple(re.sub(r"\s+", "", test) for test in raw["test_list"]),
    )


def candidates():
    for dataset, (_, sha) in SOURCES.items():
        if digest(RAW / (dataset + ".jsonl")) != sha:
            raise ValueError("Raw source changed: " + dataset)
    prior = {r["prompt_id"] for phase in PRIOR for r in panel(phase)}
    math = []
    previous = {
        re.sub(r"\W+", " ", r["prompt"].lower()).strip()
        for phase in PRIOR
        for r in panel(phase)
        if r["dataset"] == "gsm8k"
    }
    for row in read_jsonl(RAW / "gsm8k.jsonl"):
        question = row["question"]
        pid = "gsm8k/" + hashlib.sha256(question.encode()).hexdigest()[:16]
        key = re.sub(r"\W+", " ", question.lower()).strip()
        if pid not in prior and key not in previous:
            if numeric_answer(row["answer"]) is None:
                raise ValueError(pid)
            math.append(
                dict(
                    prompt_id=pid,
                    dataset="gsm8k",
                    split="evaluation",
                    prompt=question,
                    answer=row["answer"],
                )
            )
            previous.add(key)
    mbpp = sorted(read_jsonl(RAW / "mbpp.jsonl"), key=lambda r: r["task_id"])
    used = [set() for _ in range(3)]
    for raw in mbpp:
        if f"mbpp/{raw['task_id']}" in prior:
            for s, k in zip(used, signatures(raw)):
                s.add(k)
    code = []
    for raw in mbpp:
        keys = signatures(raw)
        if any(k in s for k, s in zip(keys, used)):
            continue
        p = code_problem(raw)
        if p:
            for s, k in zip(used, keys):
                s.add(k)
            code.append((p, raw))
    return math, code


def lock(image, out):
    from sglang_engine import CHECKPOINTS
    from transformers import AutoTokenizer

    out.mkdir(parents=True)
    math, code = candidates()
    cmd = container_command(image)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("APPTAINER", "SINGULARITY"))
    }
    with TemporaryDirectory() as tmp:
        positive = f"import socket,os\nassert not os.path.exists({str(out)!r})\nassert {{n for _,n in socket.if_nameindex()}}<={{'lo'}}"
        if not evaluate(cmd, positive, tmp, env) or evaluate(
            cmd, "raise AssertionError", tmp, env
        ):
            raise ValueError("Isolated grader controls failed")

        def reference(pair):
            p, raw = pair
            return evaluate(
                cmd,
                raw["code"]
                + "\n\n"
                + p["test"]
                + "\ncheck("
                + p["entry_point"]
                + ")\n",
                tmp,
                env,
            )

        with ThreadPoolExecutor(
            max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
        ) as pool:
            flags = list(pool.map(reference, code))
    rows = math + [p for (p, _), success in zip(code, flags) if success]
    failed = [p["prompt_id"] for (p, _), success in zip(code, flags) if not success]
    if len(failed) > len(code) * 0.1:
        raise ValueError("More than 10% original canonical failures")
    key = "Qwen/Qwen3-8B"
    tokenizer = AutoTokenizer.from_pretrained(
        key, revision=CHECKPOINTS[key], local_files_only=True
    )
    lengths = {}
    for p in rows:
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": format_prompt(p)}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        lengths[p["prompt_id"]] = len(tokens)
    too_long = sorted(k for k, v in lengths.items() if v >= 1024)
    rows = [r for r in rows if r["prompt_id"] not in too_long]
    # Deterministically interleave domains in exactly the same order for all six methods.
    rows.sort(
        key=lambda r: hashlib.sha256(
            ("tinyml-extension-v1/" + r["prompt_id"]).encode()
        ).digest()
    )
    ids = {r["prompt_id"] for r in rows}
    if len(ids) != len(rows):
        raise ValueError("Duplicate extension row")
    manifest = MAN / "extension.jsonl"
    if manifest.exists() and read_jsonl(manifest) != rows:
        raise ValueError("Existing locked extension differs")
    write_jsonl(manifest, rows)
    write_jsonl(out / "extension.jsonl", rows)
    write_json(
        out / "lock.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],
            sha256=digest(manifest),
            prior={s: digest(MAN / (s + ".jsonl")) for s in PRIOR},
            inputs={s: v[1] for s, v in SOURCES.items()},
            candidates=dict(gsm8k=len(math), mbpp=len(code)),
            counts={d: sum(r["dataset"] == d for r in rows) for d in ("gsm8k", "mbpp")},
            exclusions=dict(canonical_failed=failed, context_limit=too_long),
            input_tokens={pid: lengths[pid] for pid in sorted(ids)},
            methods=ORDER,
            direct="draft-only INT8 output projection, BF16 verifier",
            hierarchy="q276 with W8 output projection",
            estimand="paired summed completion time and per-dataset accuracy difference vs BF16 and matched direct",
            quality_lower_threshold=-0.01,
            script_sha256=digest(Path(__file__)),
            grader_image_sha256=digest(image),
        ),
    )
    print(
        len(rows),
        "locked",
        len(failed),
        "canonical exclusions",
        len(too_long),
        "context exclusions",
    )


def extension_trial(method, stage, replica, gpu, directory, locked_counts):
    study, trial = configuration(
        method, "smoke" if stage == "guard" else "confirmation", replica, gpu, directory
    )
    if stage == "extension":
        study["evaluation_per_dataset"] = locked_counts
    if method in ("dflash", "dflash-relaxed"):
        study["sglang"]["extra_env"]["TINYML_HIER_MODE"] = "draft-w8"
    prompts = panel("smoke" if stage == "guard" else "extension")
    validate_manifest(prompts, trial.phase, study)
    return study, trial, prompts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("lock", "panel", "grade"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--image", type=Path)
    p.add_argument("--replica", type=Path)
    p.add_argument("--lock", type=Path)
    p.add_argument("--worker", nargs=2, metavar=("METHOD", "STAGE"))
    args = p.parse_args()
    out = args.out.resolve()
    if args.stage == "lock":
        lock(args.image.resolve(), out)
        return
    spec = json.loads(args.lock.read_text())
    if digest(MAN / "extension.jsonl") != spec["sha256"] or len(
        panel("extension")
    ) != sum(spec["counts"].values()):
        raise ValueError("Locked input set differs")
    dest = out / "extension"
    if args.stage == "grade":
        from tools.engaging_grade import publish_grades

        before = json.loads((dest / "paired.json").read_text())

        def analyze(rows):
            result = summarize(rows)
            if any(
                r["completion_time_speedup"]
                != before[name][group]["completion_time_speedup"]
                for name, groups in result.items()
                for group, r in groups.items()
            ):
                raise ValueError("Grading changed timed rows")
            return result

        publish_grades(
            args.image.resolve(),
            dest,
            "extension",
            {m: dest / m / "records.jsonl" for m in ORDER},
            analyze,
        )
        return
    if args.worker:
        method, stage = args.worker
        if method not in METHODS or stage not in ("guard", "extension"):
            raise ValueError("Unknown study condition")
        proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
        if proof["job"] != os.environ["SLURM_JOB_ID"]:
            raise ValueError("New allocation")
        os.environ["TINYML_GPU_UUID"] = proof["uuid"]
        directory = out / stage / method
        study, trial, rows = extension_trial(
            method, stage, args.replica, proof["gpu"], directory, spec["counts"]
        )
        with monitor_gpu(directory.with_name(method + "-gpu.csv")):
            counts = run([trial], rows, study, "sglang", str(directory))
        if counts != {"ok": len(rows), "unsupported": 0, "error": 0}:
            raise ValueError(counts)
        return
    for method in METHODS:
        extension_trial(
            method,
            "extension",
            args.replica,
            "preflight",
            dest / method,
            spec["counts"],
        )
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
    proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
    if (
        proof != identity(args.replica)
        or proof["replica"]["model.safetensors"]
        != "dbd42cd3368e9156ab7d7e695ccf95580ce4ef80b0b477d4b90374f7865d8715"
    ):
        raise ValueError("Expected the tested W8 variant in this allocation")

    def collect(m, stage):
        directory = out / stage / m
        directory.parent.mkdir(parents=True, exist_ok=True)
        log = directory.with_suffix(".log")
        invoke(
            [
                "tools.engaging.quality_extension",
                "panel",
                "--worker",
                m,
                stage,
                "--out",
                str(out),
                "--replica",
                str(args.replica),
                "--lock",
                str(args.lock),
            ],
            log,
        )
        logtext = log.read_text()
        if m in ("dflash", "dflash-relaxed") and (
            "tinyml draft W8 ready" not in logtext
            or not any(
                message in logtext
                for message in (
                    "tinyml draft W8 graph sampler installed",
                    "tinyml draft W8 eager sampler used",
                )
            )
        ):
            raise ValueError("Draft quantization was not activated")
        rows = read_jsonl(directory / "records.jsonl")
        check_records(
            rows,
            [
                p["prompt_id"]
                for p in panel("smoke" if stage == "guard" else "extension")
            ],
        )
        return rows

    guards = {m: collect(m, "guard") for m in ("dflash", "dflash-relaxed")}
    from sglang_engine.runtime import sglang_runtime

    study, trial = configuration("bf16", "smoke", args.replica, proof["gpu"], out)
    oracle = sglang_runtime(trial.experiment, study)
    try:
        checks = oracle_check(
            guards, oracle, {p["prompt_id"]: p for p in panel("smoke")}
        )
    finally:
        oracle.close()
    write_json(out / "w8-direct-smoke.json", checks)
    tables = {m: collect(m, "extension") for m in ORDER}
    write_json(dest / "identity.json", proof)
    write_json(dest / "extension-lock.json", spec)
    write_json(dest / "paired.json", summarize(tables))


if __name__ == "__main__":
    main()
