"""Compare within-card speedups by resampling the same prompt on both cards."""

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_run import digest, load, paired_ratio, read_jsonl


def timings(folder, result, arm):
    suite = result["suite"]
    path = (
        folder / arm / "records.jsonl"
        if suite == "controls"
        else (
            folder
            / ("evaluation" if suite == "frontier" else "timed")
            / arm
            / "method/records.jsonl"
        )
    )
    if digest(path) != result["arms"][arm]["records_sha256"]:
        raise ValueError(f"Timed records changed for {arm}")
    rows = read_jsonl(path)
    task_keys = (
        "dataset",
        "prompt_id",
        "prompt_tokens",
        "generation_budget",
        "max_seq_len",
    )
    return (
        [tuple(r[k] for k in task_keys) for r in rows],
        np.array([r["latency_s"] for r in rows]),
        np.array([r["completion_tokens"] for r in rows]),
        [r["token_ids"] for r in rows],
    )


def same_output_subset(records, indices):
    candidate = np.array([records[0][3][i] == records[2][3][i] for i in indices])
    baseline = np.array([records[1][3][i] == records[3][3][i] for i in indices])
    same = indices[candidate & baseline]
    ratio = None
    if len(same):
        a_candidate, a_baseline, l_candidate, l_baseline = (r[1][same].sum() for r in records)
        ratio = float((a_baseline / a_candidate) / (l_baseline / l_candidate))
    return {
        "candidate_identical": int(candidate.sum()),
        "baseline_identical": int(baseline.sum()),
        "both_identical": len(same),
        "relative_speedup_on_both_identical": ratio,
    }


def compare(a6000, l40s, a_folder, l_folder):
    if (a6000["gpu"], l40s["gpu"]) != ("NVIDIA RTX A6000", "NVIDIA L40S"):
        raise ValueError("Expected RTX A6000 and L40S results in that order")
    for key in (
        "suite",
        "model",
        "model_revisions",
        "production_checkpoint_sha256",
        "driver",
        "cuda",
        "torch",
        "sglang",
        "sglang_commit",
        "native_input_sha256",
        "ordered_ids_sha256",
    ):
        if a6000[key] != l40s[key]:
            raise ValueError(f"Different {key} in the hardware runs")
    suite = a6000["suite"]
    if suite == "controls":
        pairs = [("hier-exact", "dflash"), ("hier-relaxed", "dflash-relaxed")]
    elif suite == "middle":
        packed = a6000["packed_checkpoints"]
        if set(packed) != {"int4", "int8"} or packed != l40s["packed_checkpoints"]:
            raise ValueError("Packed middle-model weights or physical layout differ")
        pairs = []
        for delta in (0, 1):
            for precision in ("int4", "nvfp4", "int8"):
                pairs.append((f"{precision}-{delta}", f"direct-{delta}"))
            pairs.append((f"int4-{delta}", f"int8-{delta}"))
    elif suite == "dense":
        pairs = [
            (f"{candidate}-{delta}", f"{reference}-{delta}")
            for delta in (0, 1)
            for candidate, reference in (("bf16", "direct"), ("nvfp4", "direct"), ("bf16", "nvfp4"))
        ]
    elif suite in ("frontier", "chat"):
        tags = (
            ["d0", "d025", "d05", "d1"]
            if suite == "frontier"
            else ["0", "0.25", "0.5", "1"]
        )
        pairs = [(f"hier-{tag}", f"direct-{tag}") for tag in tags]
        pairs.append(
            ("hier-d0-k48", "direct-d0")
            if suite == "frontier"
            else ("hier-exact48", "direct-0")
        )
    else:
        raise ValueError("Expected controls, frontier, chat, middle precision or dense control")
    differences = sorted(
        k
        for k in a6000["engine_source_sha256"].keys() | l40s["engine_source_sha256"]
        if a6000["engine_source_sha256"].get(k) != l40s["engine_source_sha256"].get(k)
    )
    comparisons, unavailable = {}, []
    for hier, direct in pairs:
        key = f"{hier}_vs_{direct}"
        if any(key not in run["paired"] for run in (a6000, l40s)):
            unavailable.append(key)
            continue
        for name in (hier, direct):
            if a6000["arms"][name]["policy"] != l40s["arms"][name]["policy"]:
                raise ValueError(f"Different {name} configurations across hardware")
        records = [
            timings(folder, summary, name)
            for folder, summary in ((a_folder, a6000), (l_folder, l40s))
            for name in (hier, direct)
        ]
        ids = records[0][0]
        if len(set(ids)) != len(ids) or any(r[0] != ids for r in records[1:]):
            raise ValueError(
                "The four methods did not receive identical ordered inputs and budgets"
            )
        domains = np.array([row[0] for row in ids])
        groups = {d: np.flatnonzero(domains == d) for d in sorted(set(domains))}
        values = [[r[index] for r in records] for index in (1, 2)]
        out = {
            "all": paired_ratio(
                values,
                list(groups.values()),
                "a6000_completion_speedup",
                "l40s_completion_speedup",
            )
        }
        out.update(
            {
                d: paired_ratio(
                    values, [g], "a6000_completion_speedup", "l40s_completion_speedup"
                )
                for d, g in groups.items()
            }
        )
        for domain, observed in out.items():
            indices = np.arange(len(ids)) if domain == "all" else groups[domain]
            observed["across_card_token_sequences"] = same_output_subset(records, indices)
            for run, field in (
                (a6000, "a6000_completion_speedup"),
                (l40s, "l40s_completion_speedup"),
            ):
                original = run["paired"][key][domain]["completion_time_speedup"][
                    "estimate"
                ]
                if not np.isclose(observed[field], original):
                    raise ValueError(
                        "Rebuilt totals differ from the within-card comparison"
                    )
        comparisons[key] = out
    return dict(
        model=a6000["model"],
        workload=suite,
        jobs={"a6000": a6000["job"], "l40s": l40s["job"]},
        different_engine_source_files=differences,
        different_experiment_scripts=a6000["experiment_script_sha256"]
        != l40s["experiment_script_sha256"],
        native_input_sha256=a6000["native_input_sha256"],
        unavailable=unavailable,
        comparisons=comparisons,
        interval_scope="Prompt-level uncertainty conditional on these allocations, stratified by dataset.",
        equal_output_scope="The subset requires each method to produce identical tokens on both cards. Its timing ratio is descriptive and selected after generation.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("a6000_summary", "l40s_summary", "a6000_run", "l40s_run", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = compare(
        load(args.a6000_summary), load(args.l40s_summary), args.a6000_run, args.l40s_run
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
