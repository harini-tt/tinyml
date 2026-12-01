"""Grade the five saved Llama Standard configurations on isolated Modal CPUs."""

import hashlib
import json
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from modal_b200 import LOCAL, REMOTE, STORAGE, execute_humaneval, grade_app, volume


MANIFEST_SHA = "e68e4977b32fbbe382eb0dca34c999e6138664a22a7f5b94fcb3b90b6d3b27ed"
SERIAL_RUN = STORAGE / "runs/fourmodel-tuned-v1-llama31-8b"
BATCH_RUN = STORAGE / "runs/llama-l40s-batch-v1"
RESULT = STORAGE / "results/llama-l40s-standard-quality-v1.json"
ARMS = ("direct_stock_d0", "direct_d0", "hier_d0", "direct_d1", "hier_d1")
PAIRS = (("direct_stock_d0", "hier_d0"), ("direct_d0", "hier_d0"), ("direct_d1", "hier_d1"))
GRADED_DATASETS = ("gsm8k", "humaneval", "mbpp")

app = modal.App("tinyml-llama-l40s-quality").include(grade_app)
image = None
if modal.is_local():
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("numpy")
        .env({"PYTHONPATH": str(REMOTE)})
        .add_local_python_source("modal_b200", "config", "data")
        .add_local_file(LOCAL / "tools/engaging_stats.py", str(REMOTE / "tools/engaging_stats.py"))
    )


def wait_for_batch(attempt: str) -> None:
    if not re.fullmatch(r"attempt-[a-f0-9]{12}", attempt):
        raise ValueError("Pass the attempt ID printed by the Llama batch launcher")
    receipt = BATCH_RUN / attempt / "paired-summary.json"
    print(f"Waiting for the batch report at {receipt}", flush=True)
    deadline = time.monotonic() + 4 * 60 * 60
    while time.monotonic() < deadline:
        volume.reload()
        if receipt.is_file():
            report = json.loads(receipt.read_text())
            if (
                report["manifest_sha256"] != MANIFEST_SHA
                or report["panel_prompts"] != 256
                or len(report["comparisons"]) != 8
            ):
                raise ValueError("Batch receipt does not describe the full paired sweep")
            print("The Llama batch report is complete. Grading the saved serial outputs.", flush=True)
            return
        time.sleep(45)
    raise TimeoutError(f"Batch report did not appear at {receipt}")


def grade_serial(manifest: Path, run=SERIAL_RUN, arms=ARMS, pairs=PAIRS) -> dict:
    from data import export_humaneval, grade, import_humaneval, read_jsonl, write_jsonl
    from tools.engaging_stats import comparison

    if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unexpected Standard manifest digest")
    problems = {row["prompt_id"]: row for row in read_jsonl(manifest)}
    if len(problems) != 464:
        raise ValueError("Expected all 464 Standard prompts")

    rows_by_arm = {}
    hashes = {}
    with TemporaryDirectory() as tmp:
        for arm in arms:
            path = run / arm / "records.jsonl"
            records = read_jsonl(path)
            if (
                len(records) != 464
                or {row["prompt_id"] for row in records} != problems.keys()
                or any(row["status"] != "ok" or row["manifest_sha256"] != MANIFEST_SHA
                       or row["dataset"] != problems[row["prompt_id"]]["dataset"] for row in records)
            ):
                raise ValueError(f"Unmatched or failed timing records for {arm}")
            hashes[arm] = hashlib.sha256(path.read_bytes()).hexdigest()
            export = Path(tmp) / arm
            export_humaneval(str(path), str(manifest), str(export))
            samples = read_jsonl(export / "samples.jsonl")
            tests = read_jsonl(export / "problems.jsonl")
            if len(samples) != len(tests) or len(samples) != 256:
                raise ValueError(f"Expected 256 code tasks for {arm}")

            grades = []
            chunks = ((samples[i:i + 32], tests) for i in range(0, len(samples), 32))
            for verdicts in execute_humaneval.starmap(chunks):
                grades.extend(verdicts)
            if len(grades) != 256 or any(type(g["passed"]) is not bool for g in grades):
                raise ValueError(f"Incomplete sandbox grades for {arm}")
            grade_file = export / "grades.jsonl"
            graded_file = export / "records-graded.jsonl"
            write_jsonl(grade_file, grades)
            import_humaneval(str(path), str(grade_file), str(graded_file))
            rows = read_jsonl(graded_file)
            for row in rows:
                if row["dataset"] == "gsm8k":
                    row["correct"] = grade(problems[row["prompt_id"]], row["completion"])
            rows_by_arm[arm] = [row for row in rows if row["dataset"] in GRADED_DATASETS]
            if any(type(row["correct"]) is not bool for row in rows_by_arm[arm]):
                raise ValueError(f"Missing task verdict for {arm}")
            print(f"Graded 128 math prompts and 256 code prompts for {arm}", flush=True)

    scores = {}
    for arm, rows in rows_by_arm.items():
        scores[arm] = {}
        for ds in GRADED_DATASETS:
            subset = [row for row in rows if row["dataset"] == ds]
            if len(subset) != 128:
                raise ValueError(f"Unexpected {ds} count in {arm}")
            scores[arm][ds] = {"passed": sum(row["correct"] for row in subset), "total": len(subset)}

    paired = {}
    for reference, candidate in pairs:
        result = comparison(rows_by_arm[reference], rows_by_arm[candidate])
        paired[f"{candidate}_vs_{reference}"] = {
            dataset: {key: result[dataset][key] for key in ("accuracy_difference", "wins", "losses")}
            for dataset in GRADED_DATASETS
        }
    return {
        "run": run.name,
        "manifest_sha256": MANIFEST_SHA,
        "record_sha256": hashes,
        "graders": {"gsm8k": "repository numeric exact match", "code": "isolated manifest tests"},
        "scores": scores,
        "paired": paired,
    }


@app.function(
    image=image, cpu=0.25, memory=1024, volumes={str(STORAGE): volume},
    timeout=5 * 60 * 60, max_containers=1,
)
def grade(after_attempt: str):
    wait_for_batch(after_attempt)
    if RESULT.is_file():
        raise FileExistsError(RESULT)
    report = grade_serial(STORAGE / "data/manifests/standard_v1.jsonl")
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    with RESULT.open("x") as stream:
        json.dump(report, stream, indent=2)
    volume.commit()
    print(f"Llama quality report saved at {RESULT}", flush=True)
