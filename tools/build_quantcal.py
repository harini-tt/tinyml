"""Build a larger prompt set for quantizing the replica, disjoint from both other sets.

    python tools/build_quantcal.py [GSM8K_COUNT] [--name quantcal] [--mbpp FILE --mbpp-count N]

data.prepare shuffles each benchmark with the study seed and takes the first prompts for
the calibration manifest and the next ones for the evaluation manifest. This takes the
prompts after those: GSM8K_COUNT from GSM8K (default 256) and every HumanEval problem
that is left (20). Nothing in it is ever used to measure speed or accuracy, so a replica
quantized on BF16's outputs for these prompts is tested on prompts it has not seen.

HumanEval has no more problems to give, so --mbpp adds code prompts from MBPP
(github.com/google-research/google-research, mbpp/mbpp.jsonl), rewritten in HumanEval's
form (signature plus docstring) and labelled as the humaneval dataset so that they get
the same instruction. They are only ever used to quantize.

Writes data/manifests/NAME.jsonl (not tracked; upload it to the Modal Volume).
"""
import argparse
import hashlib
import json
import random
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def mbpp_prompt(row: dict) -> dict | None:
    """One MBPP problem as a HumanEval-style prompt, or None if it has no plain entry point."""
    tests = row.get("test_list") or []
    defined = dict(re.findall(r"^def (\w+)\((.*)\)\s*:", row["code"].replace("\r", ""), re.M))
    called = next((name for name in defined if tests and re.search(rf"\b{name}\(", tests[0])), None)
    if called is None:
        return None
    example = tests[0].removeprefix("assert ").strip()
    prompt = f'\ndef {called}({defined[called]}):\n    """ {row["text"].strip()}\n    >>> {example}\n    """\n'
    return {"prompt_id": f"mbpp/{row['task_id']}", "dataset": "humaneval", "prompt": prompt,
            "entry_point": called, "test": ""}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("gsm8k_count", nargs="?", type=int, default=256)
    parser.add_argument("--name", default="quantcal")
    parser.add_argument("--mbpp", help="Path to mbpp.jsonl")
    parser.add_argument("--mbpp-count", type=int, default=256)
    parser.add_argument("--check-existing", action="store_true", help="Verify an existing manifest before reuse")
    args = parser.parse_args(argv)
    study = tomllib.loads((ROOT / "configs/study.sglang.toml").read_text())
    used = {name: study["calibration_per_dataset"] + study["evaluation_per_dataset"] for name in ("gsm8k", "humaneval")}
    rows = []
    for dataset in ("gsm8k", "humaneval"):
        normalized = []
        for line in (ROOT / "data" / "raw" / f"{dataset}.jsonl").open():
            row = json.loads(line)
            if dataset == "gsm8k":
                identifier = "gsm8k/" + hashlib.sha256(row["question"].encode()).hexdigest()[:16]
                normalized.append({"prompt_id": identifier, "dataset": dataset, "prompt": row["question"],
                                   "answer": row["answer"]})
            else:
                normalized.append({"prompt_id": row["task_id"], "dataset": dataset, "prompt": row["prompt"],
                                   "entry_point": row["entry_point"], "test": row["test"]})
        normalized.sort(key=lambda r: r["prompt_id"])
        random.Random(f"{study['seed']}:{dataset}").shuffle(normalized)  # Same order as data.prepare.
        rest = normalized[used[dataset]:]
        rows += rest[: args.gsm8k_count] if dataset == "gsm8k" else rest
    if args.mbpp:
        problems = [json.loads(line) for line in Path(args.mbpp).open() if line.strip()]
        code = [prompt for prompt in map(mbpp_prompt, problems) if prompt]
        code.sort(key=lambda r: r["prompt_id"])
        random.Random(f"{study['seed']}:mbpp").shuffle(code)
        rows += code[: args.mbpp_count]
    taken = {r["prompt_id"] for r in rows}
    assert len(taken) == len(rows), "duplicate prompts"
    for name in ("calibration", "evaluation"):
        other = {json.loads(line)["prompt_id"] for line in (ROOT / "data" / "manifests" / f"{name}.jsonl").open()}
        assert not taken & other, f"overlap with the {name} manifest"
    path = ROOT / "data" / "manifests" / f"{args.name}.jsonl"
    content = "".join(json.dumps(dict(r, split="calibration")) + "\n" for r in rows)
    if path.exists() and args.check_existing:
        if path.read_text() != content:
            raise ValueError(f"Existing calibration manifest differs: {path}")
    else:
        path.write_text(content)
    counts = {
        "gsm8k": sum(r["dataset"] == "gsm8k" for r in rows),
        "humaneval": sum(r["prompt_id"].startswith("HumanEval/") for r in rows),
        "mbpp": sum(r["prompt_id"].startswith("mbpp/") for r in rows),
    }
    print(counts, "->", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
