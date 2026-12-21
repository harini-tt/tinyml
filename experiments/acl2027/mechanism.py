"""Quantify the contribution of the first rejection and its discarded suffix.

Every ratio below is pooled across buffers. A reached position either passes
or is the first rejection. No independence assumption is required.
"""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from .survival import load, accepted
from .inference import sample_index, ci_ratio, outcsv


def summarize(series):
    # Components: submitted, accepted, failures, rescued, saved tokens, wholly saved.
    total, kept, failed, forgiven, extra, whole = series.T
    reached = kept + failed
    q = failed / reached
    w = (total - kept) / failed
    share = kept / total
    assert np.allclose(share, (1 - q) / (1 - q + q * w))
    return (q, w, share)


def rescue(raw, output):
    exact = load(raw, "exp3_delta_a", "hier_k64_d0", 64)
    relaxed = load(raw, "exp3_delta_c", "hier_k64_d1", 64)
    table = []
    decomposition = []
    for task in ("all", "gsm8k", "humaneval", "mbpp", "chat"):
        sample = {c["pid"]: c["ds"] for c in exact if task == "all" or c["ds"] == task}
        ids = sorted(sample)
        index = sample_index([sample[x] for x in ids])

        def collect(data, d, sample=sample, ids=ids):
            counts = defaultdict(lambda: np.zeros(6, dtype=int))
            for c in data:
                pid = c["pid"]
                if pid not in sample:
                    continue
                n = c["drafted"]
                a = c["accepted"]
                alt = accepted(c, d)
                assert alt >= a
                counts[pid] += np.array([n, a, a < n, a < alt, alt - a, a < n and alt == n])
            assert set(counts) == set(ids)
            return np.stack([counts[x] for x in ids])

        for delta in (0.0001, 0.25, 0.5, 1.0):
            x = collect(exact, delta)
            n, a, f, allowed, extra, whole = x.sum(0)
            assert f > 0 and allowed > 0
            gain = ci_ratio(100 * x[:, 4], x[:, 0], index)
            table.append(
                dict(
                    task=task,
                    delta=delta,
                    submitted=n,
                    baseline=a,
                    failures=f,
                    forgiven=allowed,
                    lifted_pct=100 * allowed / f,
                    extra=extra,
                    added_per_forgiven=extra / allowed,
                    entire_saved=whole,
                    replay_pct=100 * (a + extra) / n,
                    gain_pp=gain["estimate"],
                    lo=gain["lo"],
                    hi=gain["hi"],
                )
            )
        for observed, source_delta in [(exact, 0.0), (relaxed, 1.0)]:
            x = collect(observed, 1.0)
            q, w, share = summarize(x.sum(0, keepdims=True))
            risk = ci_ratio(100 * x[:, 2], x[:, 1] + x[:, 2], index)
            wet = ci_ratio(x[:, 0] - x[:, 1], x[:, 2], index)
            decomposition.append(
                dict(
                    task=task,
                    delta=source_delta,
                    hazard_pct=risk["estimate"],
                    hazard_lo=risk["lo"],
                    hazard_hi=risk["hi"],
                    lost_per_rejection=wet["estimate"],
                    lost_lo=wet["lo"],
                    lost_hi=wet["hi"],
                    share_pct=100 * share.item(),
                )
            )
    outcsv(output, "rescue", table)
    outcsv(output, "rejection_cost", decomposition)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rescue(a.raw, a.out)
