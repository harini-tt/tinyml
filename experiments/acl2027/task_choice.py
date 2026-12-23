"""Sensitivity to selecting a different direct decoder on every benchmark.

Usage: python -m experiments.acl2027.task_choice analysis/challenges analysis/nested analysis/transfer
The timing numerator is a sum of per-task times. All choices use the same
denominator, so maxima of centered bootstrap errors separate by task. No
enumeration of the Cartesian product or fine-grained timing oracle is needed.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 20261223
EXACT = ("direct0", "fd0")
PREFIX = EXACT + ("dg",)
TWO_WAY = PREFIX + ("dbfast", "fdb")
LOCAL = TWO_WAY + ("direct1", "fd1")


def panels(name):
    assert name in ("challenges", "nested", "transfer")
    if name == "nested":
        return [("routeS", TWO_WAY + ("db", "routeD", "routeF"))]
    extra = () if name == "transfer" else ("db",)
    matched = () if name == "transfer" else ("d4",)
    return [("s1", LOCAL + extra + matched), ("adapt", TWO_WAY + extra), ("sg", PREFIX)]


def estimates(parts):
    """parts[task][resample, method] is seconds, row 0 original, column 0 STEVE."""
    assert len(parts) >= 1 and len({x.shape for x in parts}) == 1
    assert all(np.all(np.isfinite(x)) and np.min(x) > 0 for x in parts)
    all_time = np.stack(parts)
    denominator = all_time[:, :, 0].sum(axis=0)
    ratios = all_time[:, :, 1:] / denominator[None, :, None]
    # The relative time of a fixed portfolio is sum_t ratios[t, b, portfolio[t]].
    by_task = ratios[:, 0, :]
    best = by_task.argmin(axis=1)
    estimate = by_task.min(axis=1).sum()
    single = by_task.sum(axis=0)
    error = ratios[:, 1:, :] - by_task[:, None, :]
    # One-sided simultaneous bootstrap lower limit. The quantile estimates
    # the largest overestimate over all fixed benchmark-to-method mappings.
    peak = error.max(axis=2).sum(axis=0)
    lower = estimate - float(np.quantile(peak, .95, method="higher"))
    assert estimate <= single.min() + 1e-10
    return best, estimate, int(single.argmin()), single.min(), lower


def get_blocks(data, model, names, draws):
    elements = {arm: {} for arm in names}
    group = defaultdict(set)
    for r in data:
        if r["model"] != model or r["method"] not in elements:
            continue
        key = r["task"], r["prompt_id"], int(r["seed"])
        arm = elements[r["method"]]
        assert key not in arm
        arm[key] = float(r["seconds"])
        group[key[0]].add(key[1])
    rows = elements[names[0]]
    assert rows and all(row.keys() == rows.keys() for row in elements.values())
    seeds = sorted({k[-1] for k in rows})
    rng = np.random.default_rng(SEED)
    times, labels = [], []
    for task, ids in sorted(group.items()):
        prompts = sorted(ids)
        n = len(prompts)
        # Aggregate paired seeds before sampling prompt IDs with replacement.
        matrix = np.array([[sum(elements[arm][task, pid, seed] for seed in seeds)
                            for arm in names] for pid in prompts])
        w = rng.multinomial(n, np.full(n, 1/n), size=draws)
        times.append(np.vstack((matrix.sum(axis=0), w @ matrix)))
        labels.append(task)
    return seeds, labels, times


def run(folder, draws=10000):
    with (folder / "per_prompt.csv").open(newline="") as f:
        data = list(csv.DictReader(f))
    output = []
    for model in ("qwen", "llama"):
        for method, refs in panels(folder.name):
            seeds, labels, times = get_blocks(data, model, (method, *refs), draws)
            choices, speed, k, single, lower = estimates(times)
            assert labels == (["alpaca", "gsm8k", "mbpp"] if folder.name == "transfer" else
                              ["chat", "gsm8k", "humaneval", "mbpp"])
            choice = "|".join(task + "=" + refs[i] for task, i in zip(labels, choices, strict=True))
            row = dict(model=model, seed_set="/".join(map(str, seeds)), method=method,
                       eligible="|".join(refs), single=refs[k], speed_single=single,
                       choices=choice, speed=speed, simultaneous_lower95=lower, resamples=draws)
            output.append(row)
            print(folder.name, model, method, refs[k], "%.4f %.4f %.4f" % (single, speed, lower), choice)
    with (folder / "task_choice.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    for directory in parser.parse_args().paths:
        run(directory)
