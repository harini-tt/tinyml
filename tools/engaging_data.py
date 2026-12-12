"""Build the original panels and freeze the Engaging confirmation panel from pinned public data."""
import ast
import gzip
import hashlib
import json
import random
import re
from pathlib import Path
import subprocess

from steve.config import load_study
from benchmarks.datasets import prepare
from steve.utils import read_jsonl, write_json, write_jsonl
from tools.build_quantcal import main as quantcal, mbpp_prompt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
MAN = ROOT / "data/manifests"
SOURCES = {
    "gsm8k": ("openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
              "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"),
    "humaneval": ("openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz",
                  "1d49078ba3e2b196b9344535bef34a43021f038fad9561d6ee7c53450609a6a2"),
    "mbpp": ("google-research/google-research/215d34f3e54ac2151a866002fdbe6243a6a04631/mbpp/mbpp.jsonl",
             "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f"),
}


def source_files():
    RAW.mkdir(exist_ok=True, parents=True)
    for name, (path, checksum) in SOURCES.items():
        dest = RAW / f"{name}.jsonl"
        if dest.exists():
            data = dest.read_bytes()
        else:
            data = subprocess.check_output(["curl", "--fail", "--silent", "--show-error", "--location",
                                            "--retry", "2", "--max-time", "60", "--proto", "=https",
                                            "https://raw.githubusercontent.com/" + path])
            if path.endswith(".gz"):
                data = gzip.decompress(data)
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"Source checksum mismatch for {name}")
        if not dest.exists():
            dest.write_bytes(data)


def code_problem(raw):
    problem = mbpp_prompt(raw)
    if not problem or raw["test_setup_code"] or len(raw["test_list"]) < 3:
        return None
    # Freeze a reproducible subset with a complete, standalone function signature.
    try:
        module = ast.parse(raw["code"])
        ast.parse(problem["prompt"].lstrip("\n") + "    pass\n")
    except (SyntaxError, ValueError):
        return None
    if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
        return None
    name = problem["entry_point"]
    hidden = [test for test in raw["test_list"][1:] if test != raw["test_list"][0]]
    if len(set(hidden)) < 2:
        return None
    test = "def check(candidate):\n    " + name + " = candidate\n"
    test += "\n".join("    " + line for item in hidden for line in item.splitlines()) + "\n"
    try:
        ast.parse(test)
    except SyntaxError:
        return None
    return dict(problem, dataset="mbpp", test=test, split="evaluation")


def main():
    source_files()
    if not MAN.exists():
        prepare(RAW / "gsm8k.jsonl", RAW / "humaneval.jsonl", str(MAN),
                load_study(ROOT / "configs/study.sglang.toml"))
    quantcal(["--check-existing"])
    quantcal(["--check-existing", "768", "--name", "quantcal2", "--mbpp", str(RAW / "mbpp.jsonl")])
    prior = {row["prompt_id"] for name in ("calibration", "evaluation", "quantcal", "quantcal2")
             for row in read_jsonl(MAN / f"{name}.jsonl")}
    groups = {"gsm8k": [], "mbpp": []}
    for r in read_jsonl(RAW / "gsm8k.jsonl"):
        pid = "gsm8k/" + hashlib.sha256(r["question"].encode()).hexdigest()[:16]
        if pid not in prior:
            groups["gsm8k"].append(dict(prompt_id=pid, dataset="gsm8k", split="evaluation",
                                        prompt=r["question"], answer=r["answer"]))
    def signatures(raw):
        return (re.sub(r"\W+", " ", raw["text"].lower()).strip(),
                re.sub(r"\s+", "", raw["code"]),
                tuple(re.sub(r"\s+", "", test) for test in raw["test_list"]))

    mbpp = read_jsonl(RAW / "mbpp.jsonl")
    fingerprints = {f"mbpp/{r['task_id']}": signatures(r) for r in mbpp}
    used = [set() for _ in range(3)]
    for pid in prior.intersection(fingerprints):
        for seen, signature in zip(used, fingerprints[pid]):
            seen.add(signature)
    for r in mbpp:
        if f"mbpp/{r['task_id']}" not in prior:
            row = code_problem(r)
            if row:
                groups["mbpp"].append(row)
    chosen = []
    for name, pool in groups.items():
        pool.sort(key=lambda r: r["prompt_id"])
        random.Random("tinyml-engaging-confirm-v1/" + name).shuffle(pool)
        if name == "mbpp":
            unique = []
            for row in pool:
                keys = fingerprints[row["prompt_id"]]
                if any(key in seen for key, seen in zip(keys, used)):
                    continue
                for key, seen in zip(keys, used):
                    seen.add(key)
                unique.append(row)
            pool = unique
        if len(pool) < 128:
            raise ValueError(f"Only {len(pool)} eligible {name} tasks")
        chosen.extend(pool[:128])
    if len({r["prompt_id"] for r in chosen} - prior) != 256:
        raise ValueError("Confirmation panel overlaps a previous split")
    path = MAN / "confirmation.jsonl"
    if path.exists():
        if read_jsonl(path) != chosen:
            raise ValueError("Existing confirmation manifest differs")
    else:
        write_jsonl(path, chosen)
    lock = {
        "sources": SOURCES, "counts": {k: 128 for k in groups},
        "panels": {k: hashlib.sha256((MAN / f"{k}.jsonl").read_bytes()).hexdigest()
                   for k in ("calibration", "evaluation", "quantcal", "quantcal2", "confirmation")},
        "primary": "paired ratio of total completion time; stratified paired prompt bootstrap",
        "quality": "per dataset, lower endpoint of paired 95% accuracy-difference interval >= -0.01",
        "exact_width": 48, "relaxed_width": 64, "relaxed_delta": 1.0,
    }
    if json.loads((ROOT / "tools/engaging/panel-lock.json").read_text()) != json.loads(json.dumps(lock)):
        raise ValueError("Reconstructed panels differ from the precommitted lock")
    path = MAN / "engaging-lock.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(lock)):
            raise ValueError("Existing panel lock differs")
    else:
        write_json(path, lock)


if __name__ == "__main__":
    main()
