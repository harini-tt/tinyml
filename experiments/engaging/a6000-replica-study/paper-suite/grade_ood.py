"""Grade completed OOD Table 1 arms with the paper's network-isolated Modal CPU worker."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from data import export_humaneval, import_humaneval, read_jsonl, write_jsonl

MANIFEST_SHA = "99fc0dd0f8a72045670663d73b72fe0b7c0d262ad4c4033432a258eeef309b06"
GRADER_SHA = "32037366c4bcb70c4a4899cbf8283d1ca4db5cdb44c580c3d99ef5d076a6cf2c"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def modal_grade(source, samples_dir, result_path):
    subprocess.run(
        ["uv", "run", "--locked", "modal", "run", "--env", "main",
         "modal_b200.py::grade_humaneval", "--export", str(samples_dir),
         "--output", str(result_path)],
        check=True, cwd=source, timeout=2100,
    )
    grades = read_jsonl(result_path)
    samples = read_jsonl(samples_dir / "samples.jsonl")
    if len(grades) != len(samples):
        raise ValueError("Modal returned an incomplete set of execution grades")
    for sample, grade in zip(samples, grades, strict=True):
        if any(grade[key] != sample[key] for key in ("task_id", "experiment_id", "completion")):
            raise ValueError("Modal graded a different sample")
        if type(grade["passed"]) is not bool:
            raise ValueError("Missing execution grade")
    return grades


def check_grader(source):
    with TemporaryDirectory() as directory:
        temp = Path(directory).resolve()
        samples = [{"task_id": task, "experiment_id": "control", "completion": completion}
                   for task, completion in [("good", "    return x + 1\n"), ("bad", "    return x - 1\n")]]
        problems = [{"task_id": s["task_id"], "prompt": "def add_one(x):\n", "entry_point": "add_one",
                     "test": "def check(candidate):\n    assert candidate(7) == 8\n"} for s in samples]
        write_jsonl(temp / "samples.jsonl", samples)
        write_jsonl(temp / "problems.jsonl", problems)
        grades = modal_grade(source, temp, temp / "grades.jsonl")
        if [g["passed"] for g in grades] != [True, False]:
            raise ValueError("The grader failed the known passing and failing controls")


def grade_arm(source, arm_dir, manifest, prompt_ids):
    raw = arm_dir / "records.jsonl"
    rows = read_jsonl(raw)
    if [r["prompt_id"] for r in rows] != prompt_ids or any(
        r["status"] != "ok" or r["manifest_sha256"] != MANIFEST_SHA for r in rows
    ):
        raise ValueError(f"Incomplete OOD panel in {arm_dir}")
    receipt_path = arm_dir / "grade-receipt.json"
    proof = {"manifest_sha256": MANIFEST_SHA, "timed_records_sha256": sha(raw),
             "grader_source_sha256": sha(source / "modal_b200.py"),
             "grader": "modal_b200.py::grade_humaneval", "grader_controls_passed": True}
    result_files = {"grades.jsonl": "grade_results_sha256", "records_graded.jsonl": "graded_records_sha256"}
    if receipt_path.exists():
        old = json.loads(receipt_path.read_text())
        if all(old.get(key) == val for key, val in proof.items()) and all(
            (arm_dir / name).is_file() and old.get(key) == sha(arm_dir / name)
            for name, key in result_files.items()
        ):
            return old
    with TemporaryDirectory(dir=arm_dir) as directory:
        temp = Path(directory)
        export_humaneval(str(raw), str(manifest), str(temp / "export"))
        grades = modal_grade(source, temp / "export", temp / "grades.jsonl")
        expected = {r["prompt_id"] for r in rows if r["dataset"] == "bigcodebench"}
        if len(grades) != 128 or {g["task_id"] for g in grades} != expected:
            raise ValueError("Expected exactly the 128 locked BigCodeBench tasks")
        import_humaneval(str(raw), str(temp / "grades.jsonl"), str(temp / "records_graded.jsonl"))
        proof["results"] = {"bigcodebench": {"prompts": len(grades), "correct": sum(g["passed"] for g in grades)}}
        for name, key in result_files.items():
            proof[key] = sha(temp / name)
            (temp / name).replace(arm_dir / name)
        receipt = temp / receipt_path.name
        receipt.write_text(json.dumps(proof, indent=2) + "\n")
        receipt.replace(receipt_path)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-source", type=Path, required=True)
    parser.add_argument("--table1", type=Path, help="If omitted, run only the two grader controls.")
    args = parser.parse_args()
    source = args.paper_source.resolve()
    if sha(source / "modal_b200.py") != GRADER_SHA:
        raise ValueError("The grader differs from the paper revision")
    check_grader(source)
    if args.table1:
        run = args.table1.resolve()
        manifest = run.parent / "input.jsonl"
        if sha(manifest) != MANIFEST_SHA:
            raise ValueError("Unexpected OOD manifest")
        ids = [r["prompt_id"] for r in read_jsonl(manifest)]
        summary = json.loads((run / "summary.json").read_text())
        if len(set(ids)) != 320 or summary.get("manifest_sha256") != MANIFEST_SHA or len(set(summary["arms"])) != 12:
            raise ValueError("Expected the complete 12-arm OOD run")
        for arm in summary["arms"]:
            result = grade_arm(source, run / arm, manifest, ids)
            print(arm, result["results"], flush=True)
