"""Exploratory simultaneous lower limits for all 32 primary task contrasts.

Run from the extracted evidence folder with Python and NumPy. The procedure
uses the same sampled prompt IDs for both models, for both drafter precision
baselines and for both measures. Bonferroni does not require independent
contrasts. All tests use one-sided percentile bootstrap limits.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


TASKS = {"gsm8k": 128, "humaneval": 128, "mbpp": 128, "chat": 80}
MODELS = ("qwen", "llama")
METHODS = ("s1", "direct1", "d4")
SEEDS = (17, 43, 109)
FAMILY = 2 * len(MODELS) * (len(METHODS) - 1) * len(TASKS)
DRAWS = 100_000


def summarize(a, probs):
    """a[prompt, model, method, measure] holds means across seeds."""
    assert a.ndim == 4 and a.shape[1:] == (2, 3, 2)
    assert np.isfinite(a).all() and a[:, :, :, 0].min() > 0.
    assert probs.shape[1] == len(a)
    assert np.min(probs) >= 0 and np.allclose(probs.sum(axis=1), 1)
    drawn = (probs @ a.reshape(len(a), -1)).reshape((-1, *a.shape[1:]))
    speed = drawn[:, :, 1:, 0] / drawn[:, :, :1, 0]
    saved = drawn[:, :, 1:, 1] - drawn[:, :, :1, 1]
    return np.stack([speed, saved], axis=-1)


def run(folder, draws=DRAWS):
    samples = defaultdict(dict)
    with (folder / "per_prompt.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] not in METHODS:
                continue
            key = (r["model"], r["method"], int(r["seed"]), r["task"])
            assert r["prompt_id"] not in samples[key]
            samples[key][r["prompt_id"]] = float(r["seconds"]), float(r["kl"])
    assert len(samples) == len(MODELS) * len(METHODS) * len(SEEDS) * len(TASKS)
    with (folder / "paired.csv").open(newline="") as f:
        original = {(r["task"], r["model"], r["ref"], r["metric"]): float(r["value"])
                    for r in csv.DictReader(f) if r["method"] == "s1"}
    rows = []
    rng = np.random.default_rng(20261223)
    for task, n in TASKS.items():
        pids = sorted(samples["qwen", "s1", 17, task])
        assert len(pids) == n
        array = np.empty((n, len(MODELS), len(METHODS), 2))
        for i, model in enumerate(MODELS):
            for j, method in enumerate(METHODS):
                runs = [samples[model, method, seed, task] for seed in SEEDS]
                assert all(sorted(r) == pids for r in runs)
                array[:, i, j, :] = [[np.mean([r[pid][k] for r in runs]) for k in (0, 1)]
                                    for pid in pids]
        estimates = summarize(array, np.full((1, n), 1/n))[0]
        batches = []
        for begin in range(0, draws, 2000):
            m = min(2000, draws-begin)
            w = rng.multinomial(n, np.full(n, 1/n), m) / n
            batches.append(summarize(array, w))
        limits = np.quantile(np.concatenate(batches), .05 / FAMILY, axis=0, method="lower")
        for (i, j, k), value in np.ndenumerate(estimates):
            model, ref = MODELS[i], METHODS[j+1]
            metric, null = [("speed", 1.), ("kl_saved", 0.)][k]
            old = original[task, model, ref, ("speed", "kl_diff")[k]]
            assert np.isclose(value, (-1 if k else 1) * old, atol=1e-10, rtol=0)
            lower = limits[i, j, k]
            rows.append(dict(model=model, task=task, ref=ref, metric=metric, value=value,
                             lower=lower, null=null, favorable=int(lower > null),
                             prompts=n, draws=draws, family=FAMILY, tail=.05/FAMILY))
    assert len(rows) == FAMILY
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("primary", type=Path, nargs="?", default=Path("analysis/primary"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise ValueError("Enable assertions")
    rows = run(args.primary)
    for m in ("speed", "kl_saved"):
        group = [r for r in rows if r["metric"] == m]
        weakest = min(group, key=lambda r: r["lower"])
        print(m, sum(r["favorable"] for r in group), "of", len(group), "minimum", weakest)
    if args.out:
        with args.out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
