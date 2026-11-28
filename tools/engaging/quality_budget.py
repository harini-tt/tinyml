"""Compare same-device task quality and completion time at a fixed workload mix."""

from functools import lru_cache

import numpy as np

from tools.engaging_stats import binomial_upper


@lru_cache(maxsize=512)
def loss_bound(wins, losses, n, tail):
    """Bound losses minus wins using simultaneous one-sided binomial limits."""
    return binomial_upper(losses, n, tail) - (1 - binomial_upper(n - wins, n, tail))


def workload_frontier(tables, *, draws=4000, seed=41255):
    ref = tables["bf16"]
    ids = [r["prompt_id"] for r in ref]
    if not ids or len(ids) != len(set(ids)) or len(tables) < 2:
        raise ValueError("Expected a unique reference and at least one comparator")
    groups = sorted({r["dataset"] for r in ref})
    strata = {g: np.array([i for i, r in enumerate(ref) if r["dataset"] == g]) for g in groups}
    weights = {g: 1 / len(groups) for g in groups}
    rng = np.random.default_rng(seed)
    resamples = {g: rng.choice(indices, size=(draws, len(indices)), replace=True) for g, indices in strata.items()}
    tail = 0.05 / (2 * len(groups))
    family = len(tables) - 1
    ref_latency = np.array([r["latency_s"] for r in ref])
    ref_pass = np.array([r["correct"] for r in ref], dtype=int)

    def standardized(values):
        return sum(weights[g] * np.r_[values[idx].mean(), values[resamples[g]].mean(axis=1)]
                   for g, idx in strata.items())

    def interval(values):
        return dict(estimate=float(values[0]), paired_95pct=np.quantile(values[1:], [0.025, 0.975]).tolist())

    baseline = standardized(ref_latency)
    result = {}
    for method, rows in tables.items():
        if (len(rows) != len(ref) or any((r["prompt_id"], r["dataset"]) != (a["prompt_id"], a["dataset"])
                or type(r["correct"]) is not bool or r["status"] != "ok" or not 0 < r["latency_s"] < np.inf
                for r, a in zip(rows, ref, strict=True))):
            raise ValueError("Paired, successfully graded results must have identical task order")
        passes = np.array([r["correct"] for r in rows], dtype=int)
        diffs = passes - ref_pass
        slower = standardized(np.array([r["latency_s"] for r in rows]))
        nominal = simultaneous = 0.
        flips = {}
        for group, idx in strata.items():
            ds = diffs[idx]
            wins, losses, n = int((ds > 0).sum()), int((ds < 0).sum()), len(ds)
            flips[group] = dict(n=n, wins=wins, losses=losses)
            if method != "bf16":
                nominal -= weights[group] * loss_bound(wins, losses, n, tail)
                simultaneous -= weights[group] * loss_bound(wins, losses, n, tail / family)
        result[method] = dict(seconds_per_request=float(slower[0]), accuracy=float(standardized(passes)[0]),
                              speedup_over_bf16=interval(baseline / slower), accuracy_difference=interval(standardized(diffs)),
                              flips=flips, lower_95_single=nominal, lower_95_selecting_among_methods=simultaneous)
    def dominates(a, b):
        faster = a["seconds_per_request"] <= b["seconds_per_request"]
        better = a["accuracy"] >= b["accuracy"]
        strict = a["seconds_per_request"] < b["seconds_per_request"] or a["accuracy"] > b["accuracy"]
        return faster and better and strict

    fastest = {}
    for name, field in (("observed", None), ("single_method_bounds", "lower_95_single"),
                        ("simultaneous_bounds", "lower_95_selecting_among_methods")):
        fastest[name] = {}
        for budget in (0.01, 0.03):
            eligible = [m for m, r in result.items() if
                        (r[field] if field else r["accuracy_difference"]["estimate"]) >= -budget]
            fastest[name][str(budget)] = min(eligible, key=lambda m: result[m]["seconds_per_request"])
    return dict(weights=weights, methods=result, fastest=fastest,
                observed_nondominated=[m for m, b in result.items() if not any(dominates(a, b) for a in result.values())],
                confidence="Model-based within-domain binomial limits for wins and losses, union bounded across domains. "
                           "The selecting-among-methods column also union bounds over nonreference arms within this panel.")
