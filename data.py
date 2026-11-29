"""Dataset splits, JSON files, and GSM8K/HumanEval scoring."""

import hashlib
import json
import random
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from config import split_counts


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: str | Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(gsm8k: str, humaneval: str, output: str, study: dict) -> None:
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    splits = {"calibration": [], "evaluation": []}
    sources = {}
    calibration_counts = split_counts(study, "calibration")
    evaluation_counts = split_counts(study, "evaluation")
    for dataset, path in (("gsm8k", gsm8k), ("humaneval", humaneval)):
        n_cal, n_eval = calibration_counts[dataset], evaluation_counts[dataset]
        raw = read_jsonl(path)
        sources[dataset] = {
            "path": str(Path(path).resolve()),
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        }
        normalized = []
        for row in raw:
            if dataset == "gsm8k":
                text = row["question"]
                identifier = "gsm8k/" + hashlib.sha256(text.encode()).hexdigest()[:16]
                normalized.append(
                    {
                        "prompt_id": identifier,
                        "dataset": dataset,
                        "prompt": text,
                        "answer": row["answer"],
                    }
                )
            else:
                normalized.append(
                    {
                        "prompt_id": row["task_id"],
                        "dataset": dataset,
                        "prompt": row["prompt"],
                        "entry_point": row["entry_point"],
                        "test": row["test"],
                    }
                )
        if len({r["prompt_id"] for r in normalized}) != len(normalized):
            raise ValueError(f"Duplicate prompt IDs in {dataset}")
        if len(normalized) < n_cal + n_eval:
            raise ValueError(f"{dataset} needs at least {n_cal + n_eval} prompts")
        normalized.sort(key=lambda row: row["prompt_id"])
        random.Random(f"{study['seed']}:{dataset}").shuffle(normalized)
        splits["calibration"].extend(normalized[:n_cal])
        splits["evaluation"].extend(normalized[n_cal : n_cal + n_eval])
    for split, rows in splits.items():
        write_jsonl(destination / f"{split}.jsonl", [dict(row, split=split) for row in rows])
    write_json(
        destination / "provenance.json",
        {
            "seed": study["seed"],
            "sources": sources,
            "calibration_per_dataset": calibration_counts,
            "evaluation_per_dataset": evaluation_counts,
        },
    )


MATH_DATASETS = frozenset({"gsm8k", "svamp"})
CODE_DATASETS = frozenset({"humaneval", "mbpp", "bigcodebench"})


def format_prompt(row: dict) -> str:
    if row["dataset"] in MATH_DATASETS:
        return (
            row["prompt"] + "\nSolve the problem. End with '#### ' followed by the numeric answer."
        )
    if row["dataset"] in CODE_DATASETS:
        return (
            "Complete the Python function below. Return only the missing continuation, "
            "with its indentation. Do not repeat the signature or use Markdown fences.\n\n"
            + row["prompt"]
        )
    return row["prompt"]


def numeric_answer(text: str) -> Decimal | None:
    # A strict final-answer contract avoids grading an intermediate reasoning number.
    final = text.rsplit("####", 1)
    if len(final) != 2:
        return None
    value = final[1].strip().replace(",", "")
    match = re.fullmatch(r"\$?([+-]?(?:\d+(?:\.\d*)?|\.\d+))\.?", value)
    if not match:
        return None
    try:
        return Decimal(match.group(1))
    except InvalidOperation:
        return None


def grade(row: dict, completion: str) -> bool | None:
    if row["dataset"] not in MATH_DATASETS:
        return None  # Code tasks remain unscored until executed-test results are imported.
    expected = numeric_answer(row["answer"])
    if expected is None:
        raise ValueError(f"Invalid {row['dataset']} answer for {row['prompt_id']}")
    return numeric_answer(completion) == expected


def export_humaneval(records_path: str, manifest_path: str, output: str) -> None:
    from pathlib import Path

    records = [r for r in read_jsonl(records_path) if r["dataset"] in CODE_DATASETS]
    if len({r["experiment_id"] for r in records}) != 1:
        raise ValueError("Export exactly one configuration at a time (filter records first)")
    problems = {r["prompt_id"]: r for r in read_jsonl(manifest_path) if r["dataset"] in CODE_DATASETS}
    grouped = {}
    for row in records:
        grouped.setdefault(row["prompt_id"], []).append(row)
    if set(grouped) != set(problems):
        raise ValueError("HumanEval export must cover the entire selected manifest")
    samples = []
    for prompt_id, repetitions in sorted(grouped.items()):
        completions = {r["completion"] for r in repetitions if r["status"] == "ok"}
        if len(completions) > 1:
            raise ValueError("Greedy timing repetitions produced different completions")
        completion = next(iter(completions), "")
        samples.append(
            {
                "task_id": prompt_id,
                "completion": completion,
                "experiment_id": repetitions[0]["experiment_id"],
            }
        )
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    write_jsonl(destination / "samples.jsonl", samples)
    write_jsonl(
        destination / "problems.jsonl",
        [
            {
                "task_id": r["prompt_id"],
                "prompt": r["prompt"],
                "entry_point": r["entry_point"],
                "test": r["test"],
                "canonical_solution": "",
            }
            for r in problems.values()
        ],
    )


def import_humaneval(records_path: str, grades_path: str, output: str) -> None:
    grades = {}
    for row in read_jsonl(grades_path):
        key = (row["experiment_id"], row["task_id"])
        if key in grades or type(row["passed"]) is not bool:
            raise ValueError("Expected one boolean executed-test result per configuration/prompt")
        grades[key] = row
    records = read_jsonl(records_path)
    for row in records:
        if row["dataset"] in CODE_DATASETS:
            result = grades[(row["experiment_id"], row["prompt_id"])]
            if row["status"] == "ok" and result["completion"] != row["completion"]:
                raise ValueError("Executed completion does not match the recorded completion")
            row["correct"] = row["status"] == "ok" and result["passed"]
    write_jsonl(output, records)
