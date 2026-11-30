"""Combine the locked results and both full-split shards without reweighting them."""

import argparse
import json
from collections import Counter
from math import exp, fsum, lgamma, log, log1p
from pathlib import Path

from summarize_locked_panel import read_rows, summarize
from tools.engaging_bench import check_trace
from tools import engaging_stats


def binomial_upper(count: int, n: int, tail: float = 0.025) -> float:
    """Evaluate the existing bound in log space for splits above 1,024 prompts."""
    if count == n:
        return 1.0
    constant = lgamma(n + 1)
    coefficients = [constant - lgamma(i + 1) - lgamma(n - i + 1) for i in range(count + 1)]
    low, high = 0.0, 1.0
    for _ in range(52):
        mid = (low + high) / 2
        p, q = log(mid), log1p(-mid)
        cdf = fsum(exp(coefficient + i * p + (n - i) * q)
                   for i, coefficient in enumerate(coefficients))
        if cdf >= tail:
            low = mid
        else:
            high = mid
    return high


def read_study(directory: Path) -> dict:
    study = json.loads((directory / "metadata.json").read_text())["study"]
    study.pop("evaluation_per_dataset")
    study["sglang"]["extra_env"].pop("TINYML_HIER_TRACE", None)
    return study


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("storage", type=Path)
    parser.add_argument("model")
    parser.add_argument("scope_map", type=Path)
    args = parser.parse_args()
    mapping = json.loads(args.scope_map.read_text())["datasets"]
    prefixes = [f"fourmodel-locked-v1-{args.model}"]
    prefixes += [f"fourmodel-full-v1-{args.model}-{shard}" for shard in ("s1", "s2")]
    reference = read_study(args.storage / "runs" / f"{prefixes[0]}-timing")
    combined_timed, combined_traced, combined_events = [], [], []
    seen = set()
    for prefix in prefixes:
        timing_path = args.storage / "runs" / f"{prefix}-timing"
        trace_path = args.storage / "runs" / f"{prefix}-trace"
        if read_study(timing_path) != reference or read_study(trace_path) != reference:
            raise ValueError(f"Study settings changed relative to the locked panel for {prefix}")
        timed = read_rows(timing_path / "records.jsonl")
        traced = read_rows(trace_path / "records.jsonl")
        ids = {row["prompt_id"] for row in traced}
        if len(ids) != len(traced) or ids & seen:
            raise ValueError(f"Repeated prompt in {prefix}")
        seen.update(ids)
        combined_timed.extend(timed)
        combined_traced.extend(traced)
        combined_events.extend(read_rows(args.storage / "results" / f"{prefix}-verifier.jsonl"))

    counts = {dataset: spec["full_split_count"] for dataset, spec in mapping.items()}
    overlaps = {
        dataset: set().union(*(set(ids) for ids in spec["known_calibration_overlap_by_checkpoint_build"].values()))
        for dataset, spec in mapping.items()
    }
    remaining = {key for spec in mapping.values() for key in spec["remaining_prompt_ids"]}
    extension_ids = {
        row["prompt_id"] for prefix in prefixes[1:]
        for row in read_rows(args.storage / "runs" / f"{prefix}-trace" / "records.jsonl")
    }
    if extension_ids != remaining:
        raise ValueError("Extension prompt IDs differ from the planned full-split complement")

    def clean(rows):
        return [r for r in rows if r["prompt_id"] not in overlaps[r["dataset"]]]

    disjoint_timed, disjoint_traced = clean(combined_timed), clean(combined_traced)
    disjoint_counts = Counter(row["dataset"] for row in disjoint_traced)
    # Only the reporting process overrides the small-panel implementation.
    engaging_stats.binomial_upper = binomial_upper
    report = {
        "model": args.model,
        "source_runs": prefixes,
        "calibration_overlap_removed_in_common_subset": {d: len(ids) for d, ids in overlaps.items()},
        "full_split": summarize(combined_timed, combined_traced, combined_events,
                                engaging_stats.comparison, check_trace, counts),
        "common_calibration_disjoint_subset": summarize(
            disjoint_timed, disjoint_traced, combined_events, engaging_stats.comparison, check_trace, disjoint_counts
        ),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
