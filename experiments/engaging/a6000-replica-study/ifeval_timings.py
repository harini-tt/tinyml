"""Summarize continued IFEval requests and pair adjacent thresholds within one allocation."""

import argparse
import hashlib
import json
from pathlib import Path

from analyze_run import arm_stats, checked_groups, load, policy
from tools.engaging_stats import comparison


def native_records(file, expected_hash, count):
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError(
            f"Native file differs from the validated quality sources: {file}"
        )
    if raw and not raw.endswith(b"\n"):
        raw = raw.rpartition(b"\n")[0]
    rows = [json.loads(line) for line in raw.splitlines()]
    if count != len(rows):
        raise ValueError("Timing and quality source counts differ")
    return rows


def on_common_prompts(left, right):
    candidates = {r["prompt_id"]: r for r in right}
    first = [r for r in left if r["prompt_id"] in candidates]
    other = [candidates[r["prompt_id"]] for r in first]
    if len(first) != min(len(left), len(right)) or not first:
        raise ValueError(
            "Expected one continued threshold to cover the other's complete native subset"
        )
    for a, b in zip(first, other, strict=True):
        if any(
            a[k] != b[k]
            for k in ("dataset", "prompt_tokens", "generation_budget", "max_seq_len")
        ):
            raise ValueError("Paired continuations have different inputs or budgets")
    return comparison(first, other)["all"]


def summarize(original, supplement, provenance):
    design = load(original / "design.json")
    ids = design["prompt_ids"]
    if len(ids) != 541 or len(set(ids)) != len(ids):
        raise ValueError("Expected 541 unique registered IFEval questions")
    if set(provenance["arms"]) != {a["name"] for a in design["arms"]}:
        raise ValueError("Quality provenance is missing registered IFEval conditions")
    jobs = {
        load(p / "gpu-smoke-passed.json")["identity"]["job"]: p
        for p in (original, supplement)
    }
    if len(jobs) != 2:
        raise ValueError("Original and continuation must have distinct allocation IDs")
    by_job = {j: {} for j in jobs}
    stats = {j: {} for j in jobs}
    for name, pieces in provenance["arms"].items():
        combined = []
        for piece in pieces:
            job = piece["job"]
            source = jobs[job] / "timed" / name / "method/records.jsonl"
            rows = native_records(source, piece["native_file_sha256"], piece["prompts"])
            subset_ids = [r["prompt_id"] for r in rows]
            checked_groups(rows, subset_ids)
            if name in by_job[job]:
                raise ValueError("Repeated native source")
            combined.extend(subset_ids)
            by_job[job][name] = rows
            stats[job][name] = dict(
                **arm_stats(rows), native_file_sha256=piece["native_file_sha256"]
            )
        if combined != ids:
            raise ValueError(
                "Timing sources do not reassemble the registered ordered panel"
            )
    paired = {}
    for job, arms in by_job.items():
        for low, high in (("hier-0.25", "hier-0.5"), ("hier-0.5", "hier-1")):
            if low not in arms or high not in arms:
                continue
            a, b = arms[low], arms[high]
            if (policy(a[0]) | {"delta": 0}) != (policy(b[0]) | {"delta": 0}):
                raise ValueError("Adjacent threshold arms differ beyond the gap")
            paired.setdefault(job, {})[high + "_vs_" + low] = on_common_prompts(a, b)
    return {
        "gpu": provenance["gpu"],
        "model": provenance["model"],
        "native_timings_by_job": stats,
        "within_job_adjacent_thresholds": paired,
        "scope": "Each ratio uses only common prompts measured within one allocation. The prefix and suffix cover different questions.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "supplement", "provenance", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = summarize(args.original, args.supplement, load(args.provenance))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
