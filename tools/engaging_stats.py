"""Paired time, throughput and quality summaries for complete matched runs."""
from collections import defaultdict
from math import comb

import numpy as np


def binomial_upper(count, n, tail=0.025):
    """One-sided Clopper-Pearson upper bound by inverting the binomial CDF."""
    if count == n:
        return 1.
    low, high = 0., 1.
    for _ in range(55):
        mid = (low + high) / 2
        cdf = sum(comb(n, i) * mid ** i * (1 - mid) ** (n - i) for i in range(count + 1))
        if cdf >= tail:
            low = mid
        else:
            high = mid
    return high


def comparison(reference, candidate):
    ref = {row["prompt_id"]: row for row in reference}
    alt = {row["prompt_id"]: row for row in candidate}
    if not ref or ref.keys() != alt.keys() or len(ref) != len(reference) or len(alt) != len(candidate):
        raise ValueError("Paired results require complete, unique prompt IDs")
    groups = defaultdict(list)
    for key in sorted(ref):
        if ref[key]["dataset"] != alt[key]["dataset"] or any(r["status"] != "ok" for r in (ref[key], alt[key])):
            raise ValueError(f"Unmatched or failed result for {key}")
        groups[ref[key]["dataset"]].append(key)
    out = {}
    for group, parts in [("all", list(groups.values()))] + [(k, [v]) for k, v in groups.items()]:
        ids = [key for part in parts for key in part]
        rng = np.random.default_rng(42)
        offset = 0
        samples = []
        for part in parts:
            samples.append(offset + rng.integers(0, len(part), size=(2000, len(part))))
            offset += len(part)
        resampled = np.concatenate(samples, axis=1)
        def totals(rows, key):
            vals = np.asarray([rows[i][key] for i in ids], dtype=float)
            return np.r_[vals.sum(), vals[resampled].sum(axis=1)]
        def estimate(values):
            low, high = np.quantile(values[1:], [0.025, 0.975])
            return {"estimate": float(values[0]), "paired_95pct": [float(low), float(high)]}
        speed = totals(ref, "latency_s") / totals(alt, "latency_s")
        length = totals(alt, "completion_tokens") / totals(ref, "completion_tokens")
        result = {"pairs": len(ids), "completion_time_speedup": estimate(speed),
                  "token_rate_speedup": estimate(speed * length), "output_length_ratio": estimate(length),
                  "caps_reference_candidate": [sum(bool(rows[i]["cap_hit"]) for i in ids) for rows in (ref, alt)],
                  "identical_outputs": sum(ref[i]["token_ids"] == alt[i]["token_ids"] for i in ids)}
        if all(type(rows[i]["correct"]) is bool for rows in (ref, alt) for i in ids):
            q = (totals(alt, "correct") - totals(ref, "correct")) / len(ids)
            result.update(accuracy_difference=estimate(q),
                          wins=sum(alt[i]["correct"] and not ref[i]["correct"] for i in ids),
                          losses=sum(ref[i]["correct"] and not alt[i]["correct"] for i in ids))
            # Simultaneous one-sided bounds for win and loss probabilities. These
            # remain meaningful when the bootstrap sees no discordant tasks.
            lower = (1 - binomial_upper(len(ids) - result["wins"], len(ids))
                     - binomial_upper(result["losses"], len(ids)))
            result.update(quality_lower_95=lower, clears_one_point_budget=lower >= -0.01)
        out[group] = result
    return out


def summarize(rows):
    pairs = [("dflash", "hier-exact"), ("dflash-relaxed", "hier-relaxed"),
             ("dflash", "hier-relaxed"), ("dflash", "replica-dflash"),
             ("replica-dflash", "hier-exact"), ("replica-dflash", "hier-relaxed")]
    pairs += [("bf16", method) for method in rows if method != "bf16"]
    return {f"{candidate}_vs_{ref}": comparison(rows[ref], rows[candidate])
            for ref, candidate in pairs}
