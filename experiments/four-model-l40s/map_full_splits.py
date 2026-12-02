"""Map the pinned full splits to the same prompt IDs used by the locked panel."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

SOURCES = {
    "gsm8k": (
        "https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
        "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    ),
    "humaneval": (
        "https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz",
        "1d49078ba3e2b196b9344535bef34a43021f038fad9561d6ee7c53450609a6a2",
    ),
    "chat": (
        "https://github.com/hemingkx/Spec-Bench/blob/fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl",
        "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04",
    ),
}
CHAT_CATEGORIES = {"writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"}
FULL_COUNTS = {"gsm8k": 1319, "humaneval": 164, "chat": 80}
LOCKED_COUNTS = {"gsm8k": 128, "humaneval": 128, "chat": 40}


def read_rows(path: Path, source: str | None = None) -> list[dict]:
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    if source and hashlib.sha256(data).hexdigest() != SOURCES[source][1]:
        raise ValueError(f"Source content differs from the pinned benchmark: {path}")
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def map_splits(full, locked, calibrations):
    coverage = {dataset: set() for dataset in full}
    for row in locked:
        dataset, key = row["dataset"], row["prompt_id"]
        expected = full[dataset][key]
        if key in coverage[dataset] or any(row[field] != value for field, value in expected.items()):
            raise ValueError(f"Unexpected locked prompt: {dataset}/{key}")
        coverage[dataset].add(key)
    if {k: len(v) for k, v in full.items()} != FULL_COUNTS:
        raise ValueError("Unexpected full split sizes")
    if {k: len(v) for k, v in coverage.items()} != LOCKED_COUNTS:
        raise ValueError("Unexpected locked panel sizes")

    result = {
        "chat_protocol": "First turn of all 80 MT-Bench items in the pinned Spec-Bench file",
        "reuse_condition": "Reuse successful locked records only if prompts and run settings match.",
        "datasets": {},
    }
    for dataset, universe in full.items():
        remaining = set(universe) - coverage[dataset]
        overlaps = {}
        for label, calibration in calibrations.items():
            ids = {r["prompt_id"] for r in calibration}
            prompts = {r["prompt"].strip() for r in calibration}
            overlaps[label] = sorted(
                key for key, item in universe.items()
                if key in ids or item["prompt"].strip() in prompts
            )
        known = set().union(*overlaps.values())
        result["datasets"][dataset] = {
            "source": SOURCES[dataset][0],
            "full_split_count": len(universe),
            "locked_panel_count": len(coverage[dataset]),
            "remaining_count": len(remaining),
            "remaining_count_excluding_known_calibration_overlap": len(remaining - known),
            "remaining_prompt_ids": sorted(remaining),
            "known_calibration_overlap_by_checkpoint_build": overlaps,
        }
    return result


def full_rows(gsm8k: Path, humaneval: Path, spec_bench: Path) -> dict:
    return {
        "gsm8k": {
            "gsm8k/" + hashlib.sha256(row["question"].encode()).hexdigest()[:16]:
            {"prompt": row["question"], "answer": row["answer"]}
            for row in read_rows(gsm8k, "gsm8k")
        },
        "humaneval": {
            row["task_id"]: {key: row[key] for key in ("prompt", "entry_point", "test")}
            for row in read_rows(humaneval, "humaneval")
        },
        "chat": {
            f'chat/{row["question_id"]}': {"prompt": row["turns"][0]}
            for row in read_rows(spec_bench, "chat")
            if row["category"] in CHAT_CATEGORIES
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gsm8k", "humaneval", "spec_bench", "locked", "pilot_calibration", "q276_calibration", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    full = full_rows(args.gsm8k, args.humaneval, args.spec_bench)
    calibrations = {
        "shared_32_sample_pilot": read_rows(args.pilot_calibration),
        "qwen3_8b_q276_rebuilt": read_rows(args.q276_calibration),
    }
    report = map_splits(full, read_rows(args.locked), calibrations)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
