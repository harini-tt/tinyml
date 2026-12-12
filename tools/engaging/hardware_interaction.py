"""Compare a hierarchy speedup across two GPUs on the identical evaluation prompts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from steve.utils import read_jsonl, write_json
from tools.engaging_bench import check_records, panel


PAIRS = {"exact": ("dflash", "hier-exact"), "relaxed": ("dflash-relaxed", "hier-relaxed")}


def ratios(rows, first, second, ids, resample):
    def total(method, field):
        values = np.array([rows[method][key][field] for key in ids], dtype=float)
        return np.r_[values.sum(), values[resample].sum(axis=1)]

    speed = total(first, "latency_s") / total(second, "latency_s")
    tokens = total(second, "completion_tokens") / total(first, "completion_tokens")
    return {"completion_time_speedup": speed, "token_rate_speedup": speed * tokens}


def paired_hardware(first_rows, second_rows, problems, samples=4000):
    ids_by_dataset = defaultdict(list)
    for row in problems:
        ids_by_dataset[row["dataset"]].append(row["prompt_id"])
    if len(set(p["prompt_id"] for p in problems)) != len(problems):
        raise ValueError("Duplicate prompt in comparison panel")
    for rows in (first_rows, second_rows):
        for method in {m for pair in PAIRS.values() for m in pair}:
            if len(rows[method]) != len(problems) or any(
                rows[method][p["prompt_id"]]["dataset"] != p["dataset"] for p in problems
            ):
                raise ValueError("Mismatched dataset or incomplete GPU panel")
    by_group = {"all": list(ids_by_dataset.values())}
    by_group.update({name: [keys] for name, keys in ids_by_dataset.items()})
    result = {}
    for group, strata in by_group.items():
        rng = np.random.default_rng(22701)
        indices, ids = [], []
        for stratum in strata:
            indices.append(len(ids) + rng.integers(len(stratum), size=(samples, len(stratum))))
            ids.extend(stratum)
        resample = np.concatenate(indices, axis=1)
        result[group] = {}
        for policy, (reference, candidate) in PAIRS.items():
            a = ratios(first_rows, reference, candidate, ids, resample)
            b = ratios(second_rows, reference, candidate, ids, resample)
            row = {"prompts": len(ids)}
            for metric, first_speed in a.items():
                second_speed = b[metric]
                value = second_speed / first_speed
                row[metric] = dict(
                    first=float(first_speed[0]),
                    second=float(second_speed[0]),
                    second_over_first=float(value[0]),
                    prompt_bootstrap_95=np.quantile(value[1:], [0.025, 0.975]).tolist(),
                )
            row["same_tokens_across_devices"] = {
                method: sum(
                    first_rows[method][k]["token_ids"] == second_rows[method][k]["token_ids"]
                    for k in ids
                )
                for method in (reference, candidate)
            }
            result[group][policy] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    inputs = (args.first, args.second)
    identities = [json.loads((d / "identity.json").read_text()) for d in inputs]
    for field in ("source", "replica", "model_revisions", "panels", "torch", "cuda", "sglang_source"):
        if identities[0][field] != identities[1][field]:
            raise ValueError(f"Hardware comparison changes {field}")
    if identities[0]["job"] == identities[1]["job"]:
        raise ValueError("Expected two independent allocations")
    problems = panel("evaluation")
    ids = [p["prompt_id"] for p in problems]
    panels = []
    for d in inputs:
        rows = {}
        for method in {m for pair in PAIRS.values() for m in pair}:
            records = read_jsonl(d / method / "records.jsonl")
            check_records(records, ids)
            rows[method] = {r["prompt_id"]: r for r in records}
        panels.append(rows)
    for p in ids:
        counts = {(r[m][p]["prompt_tokens"], r[m][p]["generation_budget"]) for r in panels for m in r}
        if len(counts) != 1:
            raise ValueError(f"Prompt or generation budget differs at {p}")
    write_json(
        args.output,
        dict(
            allocations=[{k: i[k] for k in ("job", "gpu", "uuid", "driver")} for i in identities],
            results=paired_hardware(*panels, problems),
        ),
    )


if __name__ == "__main__":
    main()
