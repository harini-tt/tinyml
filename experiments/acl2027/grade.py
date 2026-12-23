"""Regrade the exact saved rows. Execute model-generated code only in disposable sandboxes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from collections import Counter

from benchmarks.datasets import grade
from .panels import digest, read, STD

IMAGE = "python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14"
TASKS = ("gsm8k", "humaneval", "mbpp")


def execute(context, program, seconds=10):
    """Each script runs unprivileged with no mounts, host secrets or network."""
    cmd = [
        "docker",
        "--context",
        context,
        "run",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--pids-limit",
        "16",
        "--security-opt",
        "no-new-privileges",
        "--cap-drop",
        "ALL",
        "--memory",
        "512m",
        "--user",
        "65534:65534",
        "-i",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=16m",
        "--workdir",
        "/tmp",
        "--pull",
        "never",
        IMAGE,
        "timeout",
        "-s",
        "KILL",
        str(seconds) + "s",
        "python",
        "-I",
        "-B",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        input=program.encode("utf-8"),
        timeout=seconds + 45,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if proc.returncode not in (0, 1, 124, 137):
        raise ValueError(f"Unexpected sandbox process result {proc.returncode}")
    return proc.returncode


def smoke(context):
    cases = [
        (
            'import os, socket\nassert os.getuid()==65534\nassert not os.path.exists("/Users")\nassert not os.access("/",os.W_OK)\nassert len(socket.if_nameindex())==1\n',
            True,
        ),
        ("assert 1+1 == 3", False),
        ("import time; time.sleep(4)", False),
        ("def f(x): return x*x\ndef check(f): assert f(5)==25\ncheck(f)", True),
        ("def f(x): return x\ndef check(f): assert f(5)==25\ncheck(f)", False),
    ]
    status = [execute(context, p, 1) for p, _ in cases]
    assert [s == 0 for s in status] == [ok for _, ok in cases] and status[2] in (124, 137), status
    print("sandbox OK", status, flush=True)


def program(problem, completion):
    return (
        problem["prompt"]
        + completion
        + "\n\n"
        + problem["test"]
        + f"\n\ncheck({problem['entry_point']})\n"
    )


def archive_paths(root):
    for model in ["llama31-8b", "qwen3-8b", "qwen3-4b", "gemma4-12b"]:
        for arm in ["direct_d0", "hier_d0", "direct_d1", "hier_d1"]:
            if model == "qwen3-8b":
                path = root / "exp2_std_table1" / arm / "records.jsonl"
            else:
                path = root / "transfer" / model / (arm + ".jsonl")
            yield model, arm, path


def study(args):
    transfer=getattr(args,"heldout",False)
    if transfer:
        from .transfer_panel import HELD
        assert not args.archive
    manifest=HELD if transfer else STD
    tasks=("gsm8k","mbpp") if transfer else TASKS
    assert digest(args.standard) == manifest
    problems = {r["prompt_id"]: r for r in read(args.standard)}
    assert len(problems) == (336 if transfer else 464)
    if args.archive:
        paths = list(archive_paths(args.archive))
        llama = json.loads(
            (Path("experiments/four-model-l40s/llama-l40s-standard-quality-v1.json")).read_text()
        )
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        paths = [(getattr(args, "run_model", "qwen3-8b"), p.parent.name, p) for p in args.records]
    args.out.mkdir(exist_ok=True, parents=True)
    args.cache.parent.mkdir(exist_ok=True, parents=True)
    results = {r["sha256"]: r["exit"] for r in read(args.cache)} if args.cache.is_file() else {}
    smoke(args.context)
    if args.smoke:
        return
    scores = []
    for model, arm, path in paths:
        rows = read(path)
        assert len(rows) == len(problems) and {r["prompt_id"] for r in rows} == problems.keys()
        if args.archive and model == "llama31-8b":
            assert digest(path) == llama["record_sha256"][arm]
        code = {}
        details = []
        for row in rows:
            pid = row["prompt_id"]
            p = problems[pid]
            ds = p["dataset"]
            if args.archive:
                assert row["manifest_sha256"] == STD and row["status"] == "ok"
                completion = row["completion"]
            else:
                completion = tokenizer.decode(row["token_ids"], skip_special_tokens=True)
            x = dict(prompt_id=pid, dataset=ds)
            if ds == "gsm8k":
                x["pass"] = grade(p, completion)
                if args.archive:
                    assert x["pass"] == row["correct"]
            elif ds in ("humaneval", "mbpp"):
                source = program(p, completion)
                key = hashlib.sha256((IMAGE + "\n" + source).encode()).hexdigest()
                if key not in results:
                    code[key] = source
                x["program_sha256"] = key
            else:
                assert ds == ("alpaca" if transfer else "chat")
                continue
            details.append(x)
        print("grade", model, arm, "new programs", len(code), flush=True)
        with args.cache.open("a", buffering=1) as cache, ThreadPoolExecutor(3) as pool:

            def dispatch(key, code=code):
                return key, execute(args.context, code[key])

            for key, status in pool.map(dispatch, code):
                results[key] = status
                cache.write(json.dumps(dict(sha256=key, exit=status)) + "\n")
        for x in details:
            if "program_sha256" in x:
                x["exit"] = results[x["program_sha256"]]
                x["pass"] = x["exit"] == 0
        assert Counter(r["dataset"] for r in details) == Counter({ds: 128 for ds in tasks})
        totals = {ds: sum(r["pass"] for r in details if r["dataset"] == ds) for ds in tasks}
        if args.archive and model == "llama31-8b":
            assert totals == {ds: llama["scores"][arm][ds]["passed"] for ds in TASKS}, totals
        print(model, arm, totals, flush=True)
        scores.append(
            dict(
                model=model,
                arm=arm,
                **totals,
                passed=sum(totals.values()),
                total=128*len(tasks),
                source_sha256=digest(path),
            )
        )
        (args.out / f"{model}-{arm}.json").write_text(
            json.dumps(
                dict(image=IMAGE, source=digest(path), manifest=manifest, samples=details), indent=1
            )
            + "\n"
        )
        with (args.out / "accuracy.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(scores[0]))
            writer.writeheader()
            writer.writerows(scores)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--standard", type=Path, required=True)
    ap.add_argument("--heldout",action="store_true")
    ap.add_argument("--context", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tokenizer", type=Path)
    ex = ap.add_mutually_exclusive_group(required=True)
    ex.add_argument("--archive", type=Path)
    ex.add_argument("--records", type=Path, nargs="+")
    study(ap.parse_args())
