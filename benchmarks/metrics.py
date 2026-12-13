"""Schedule selection, paired bootstrap, and speed/accuracy comparisons."""

import json
import math
import random
from collections import defaultdict
from statistics import mean

from steve.config import Trial, split_counts


def _validate_provenance(records):
    identities = {(r["study_sha256"], r["manifest_sha256"]) for r in records}
    if len(identities) != 1:
        raise ValueError("Records must share the same study settings and prompt manifest")


def _complete_repetitions(rows):
    return (all(r["expected_repetitions"] == len(rows) for r in rows)
            and {r["repetition"] for r in rows} == set(range(len(rows))))


def lock_schedules(records: list[dict]) -> dict:
    if not records or any(r["phase"] != "tune" or r["split"] != "calibration" for r in records):
        raise ValueError("Schedule selection requires calibration-only tuning records")
    _validate_provenance(records)
    grouped = defaultdict(lambda: defaultdict(list))
    all_prompts = {r["prompt_id"] for r in records}
    for row in records:
        trial = Trial.from_dict(row["trial"])
        if trial.experiment.delta != 0:
            raise ValueError("Primary schedule locks must use exact verification")
        schedule = json.dumps(row["trial"]["schedule"], sort_keys=True)
        grouped[trial.experiment.key][schedule].append(row)
    locks = {}
    for key, candidates in grouped.items():
        valid = []
        for schedule, rows in candidates.items():
            # exact_match is a diagnostic (near-tie flips vs. a separate BF16 run), not a gate.
            if any(r["status"] != "ok" or r["latency_s"] is None
                   or not math.isfinite(r["latency_s"]) or r["latency_s"] <= 0 for r in rows):
                continue
            by_prompt = defaultdict(list)
            by_trial = defaultdict(list)
            for row in rows:
                by_prompt[row["prompt_id"]].append(row["latency_s"])
                by_trial[(row["trial"]["index"], row["prompt_id"])].append(row)
            # The grid can cycle. Each trial must independently cover the full panel.
            trial_count = len({index for index, _ in by_trial})
            if len(by_trial) != trial_count * len(all_prompts):
                continue
            if any(not _complete_repetitions(rs) for rs in by_trial.values()):
                continue
            cost = sum(mean(times) for times in by_prompt.values())
            valid.append((cost, schedule))
        if valid:
            locks[key] = json.loads(min(valid)[1])
    return locks


def _prompt_means(rows: list[dict]) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["prompt_id"]].append(row)
    result = {}
    for prompt_id, repetitions in grouped.items():
        if not _complete_repetitions(repetitions):
            raise ValueError(f"Incomplete or duplicate timing repetitions for {prompt_id}")
        passed = [r["correct"] for r in repetitions]
        if any(value is None for value in passed):
            raise ValueError("Task accuracy is unscored; import executed HumanEval grades first")
        times = [r["latency_s"] for r in repetitions]
        if any(t is not None and (not math.isfinite(t) or t <= 0) for t in times):
            raise ValueError("Measured latency must be finite and positive")
        result[prompt_id] = {
            "latency": None if None in times else mean(times),
            # Timing repeats are not independent pass@1 samples. Any failed repeat
            # makes this prompt a failure; keep it and cap hits in the denominator.
            "correct": float(all(passed)),
        }
    return result


def paired_comparison(reference: list[dict], candidate: list[dict], samples=2000, seed=42) -> dict:
    baseline, current = _prompt_means(reference), _prompt_means(candidate)
    if set(baseline) != set(current):
        raise ValueError("Paired comparisons require identical prompt sets")
    if not baseline or samples < 1:
        raise ValueError("Need paired prompts and at least one bootstrap sample")
    ids = sorted(baseline)
    timed = all(
        baseline[i]["latency"] is not None and current[i]["latency"] is not None for i in ids
    )

    def calculate(chosen):
        speedup = None
        if timed:
            speedup = sum(baseline[i]["latency"] for i in chosen) / sum(
                current[i]["latency"] for i in chosen
            )
        loss = mean(baseline[i]["correct"] - current[i]["correct"] for i in chosen)
        return speedup, loss

    estimate = calculate(ids)
    rng = random.Random(seed)
    draws = [calculate(rng.choices(ids, k=len(ids))) for _ in range(samples)]

    def interval(column):
        if column == 0 and not timed:
            return None
        values = sorted(row[column] for row in draws)
        return [values[int(0.025 * (samples - 1))], values[int(0.975 * (samples - 1))]]

    return {
        "speedup": estimate[0],
        "speedup_ci95": interval(0),
        "accuracy_loss": estimate[1],
        "accuracy_loss_ci95": interval(1),
        "accuracy": mean(current[i]["correct"] for i in ids),
        "prompts": len(ids),
    }


def summarize(records: list[dict], study: dict) -> list[dict]:
    if not records or any(
        r["phase"] != "evaluation" or r["split"] != "evaluation" for r in records
    ):
        raise ValueError("Frontier analysis requires held-out evaluation records")
    _validate_provenance(records)
    expected = split_counts(study, "evaluation")
    groups = defaultdict(list)
    baselines = {}
    for row in records:
        groups[(row["experiment_id"], row["dataset"])].append(row)
    for (_, dataset), rows in groups.items():
        experiment = Trial.from_dict(rows[0]["trial"]).experiment
        if experiment.mode == "bf16_ar":
            baselines[(experiment.model, dataset)] = rows
    output = []
    for (experiment_id, dataset), rows in groups.items():
        experiment = Trial.from_dict(rows[0]["trial"]).experiment
        baseline = baselines.get((experiment.model, dataset))
        if baseline is None:
            raise ValueError(f"Missing BF16 baseline for {experiment.model}/{dataset}")
        if dataset not in expected or len({r["prompt_id"] for r in rows}) != expected[dataset]:
            raise ValueError(f"Evaluation prompt count for {dataset} does not match the study")
        comparison = paired_comparison(
            baseline, rows, study["analysis"]["bootstrap_samples"], study["seed"]
        )
        eligible = all(
            r["backend"].get("speedup_eligible", False) and r["status"] == "ok"
            for r in rows + baseline
        )
        checked = [r["exact_match"] for r in rows if r.get("exact_match") is not None]
        entry = {
            "experiment_id": experiment_id,
            "model": experiment.model,
            "mode": experiment.mode,
            "dataset": dataset,
            "delta": experiment.delta,
            **comparison,
            "speedup_eligible": eligible,
            # Share of BF16-verified rows token-identical to the in-run BF16 reference.
            "exact_match_rate": mean(checked) if checked else None,
            "failure_rate": mean(r["status"] != "ok" for r in rows),
            "cap_hit_rate": mean(r["cap_hit"] for r in rows),
            # Weights read per verification pass: the memory-bound cost a speedup must explain.
            "target_weight_bytes": rows[0]["backend"].get("target_weight_bytes"),
            "replica_weight_bytes": rows[0]["backend"].get("replica", {}).get("weight_bytes"),
            "accuracy_budget_status": {},
        }
        for budget in study["analysis"]["accuracy_loss_budgets"]:
            low, high = comparison["accuracy_loss_ci95"]
            entry["accuracy_budget_status"][str(budget)] = (
                "within" if high <= budget else "outside" if low > budget else "unresolved"
            )
        if not eligible:
            # Preserve accuracy/failure information without publishing misleading speedups.
            entry["speedup"] = entry["speedup_ci95"] = None
        output.append(entry)
    for entry in output:
        peers = [
            r
            for r in output
            if r["model"] == entry["model"]
            and r["dataset"] == entry["dataset"]
            and r["speedup_eligible"]
        ]
        entry["pareto_optimal"] = entry["speedup_eligible"] and not any(
            r["speedup"] >= entry["speedup"]
            and r["accuracy"] >= entry["accuracy"]
            and (r["speedup"] > entry["speedup"] or r["accuracy"] > entry["accuracy"])
            for r in peers
        )
        directs = [r for r in peers if r["mode"] == "direct" and r["delta"] == entry["delta"]]
        entry["fastest_direct"] = (
            max(directs, key=lambda r: r["speedup"])["experiment_id"] if directs else None
        )
    return output
