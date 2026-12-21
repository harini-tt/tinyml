"""Estimate a useful nominal buffer length using only fixed-64 pilot traces.

Costs are from a separate single-request L40S development profile with the
same Qwen3-8B target. They are fixed for both slack settings and all caps.
The model ignores prefill, end-of-request censoring, last-round overshoot,
dependence between position and rejection, and cap-dependent kernel costs.
Use the curve to study cap selection, not as a forecast of absolute latency.
"""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from .survival import load, rows
from .fetch_archive import WIDTHS
from .inference import sample_index, outcsv

# Median times for 50 checks and 415 replica rounds in the independent
# L40S profile, documented in the project's Engaging technical report.
BF = 26.3
REP = 14.4


def policy(q, beta, cost=BF / REP):
    alpha = -np.log1p(-q)
    alpha = np.asarray(alpha).reshape(-1, 1)
    beta = np.asarray(beta).reshape(-1, 1)
    lo = np.zeros_like(alpha)
    hi = np.full_like(alpha, 1024.0)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        cross = np.expm1(alpha * mid) > alpha * (mid + beta * cost)
        hi = np.where(cross, mid, hi)
        lo = np.where(cross, lo, mid)
    optimum = (lo + hi) * 0.5
    # The loop condition for a block of 16 stops at the end of the
    # first inner round reaching K-8. Truncation and overshoot are omitted.
    threshold = np.asarray(WIDTHS)[None, :] - 8.0
    rate = -np.expm1(-alpha * threshold) / (-np.expm1(-alpha)) / (cost + threshold / beta)
    return optimum[:, 0], rate


def fit_counts(data, ids):
    observations = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for x in data:
        assert x["rounds"] == len(x["round_tokens"])
        observations[x["pid"]] += np.array(
            [x["accepted"] < x["drafted"], x["committed"], x["drafted"], x["rounds"]]
        )
    return np.stack([observations[i] for i in ids])


def metrics(raw, out):
    table = []
    detail = []
    for suffix, delta in [("a", 0), ("c", 1)]:
        pilot = load(raw, "exp3_delta_" + suffix, "hier_k64_d" + str(delta), 64)
        tasks = {x["pid"]: x["ds"] for x in pilot}
        ids = sorted(tasks)
        counts = fit_counts(pilot, ids)
        f, n, submitted, rounds = counts.sum(0)
        q = f / n
        b = submitted / rounds
        best, rate = policy(q, b)
        idx = sample_index([tasks[k] for k in ids])
        sf, sn, sl, sr = counts[idx].sum(1).T
        sbest, srate = policy(sf / sn, sl / sr)
        data = {}
        for cap in WIDTHS:
            root = raw / f"exp4_k_d{delta}" / f"hier_k{cap}_d{delta}"
            timed = rows(root / "records.jsonl")
            assert sorted(t["prompt_id"] for t in timed) == ids
            assert all(t["status"] == "ok" and t["ttft_s"] > 0 for t in timed)
            timed = sorted(timed, key=lambda t: t["prompt_id"])
            data[cap] = np.array(
                [
                    (t["completion_tokens"] - 1, t["latency_s"] - t["ttft_s"], t["latency_s"])
                    for t in timed
                ]
            )
        sums = np.stack([data[k].sum(0) for k in WIDTHS])
        throughput = sums[:, 0] / sums[:, 1]
        completion = 1.0 / sums[:, 2]
        best_cap = WIDTHS[np.argmax(rate[0])]
        print(
            delta,
            "q",
            round(q, 5),
            "b",
            round(b, 2),
            "L*",
            round(best[0], 2),
            "estimated cap",
            best_cap,
            "measured",
            WIDTHS[throughput.argmax()],
            WIDTHS[completion.argmax()],
        )
        for i, k in enumerate(WIDTHS):
            table.append(
                dict(
                    delta=delta,
                    cap=k,
                    threshold=k - 8,
                    q=q,
                    tokens_per_replica_round=b,
                    continuous_opt=best[0],
                    ci_lo=np.quantile(sbest, 0.025),
                    ci_hi=np.quantile(sbest, 0.975),
                    bootstrap_selected_pct=np.mean(srate.argmax(1) == i) * 100,
                    relative_prediction=rate[0, i] / rate.max(),
                    measured_decode_tok_s=throughput[i],
                    relative_decode=throughput[i] / throughput.max(),
                    completion_s=sums[i, 2],
                    relative_completion=completion[i] / completion.max(),
                )
            )
        # Estimate the rule on four folds, then assess the chosen width only on
        # the other prompts. The estimate never reads cross-width timings.
        import hashlib

        folds = {}
        for task in sorted(set(tasks.values())):
            prompt_ids = sorted(
                [k for k in ids if tasks[k] == task],
                key=lambda k: hashlib.sha256(("STEVE-ACLV1-" + k).encode()).digest(),
            )
            folds.update({p: i % 5 for i, p in enumerate(prompt_ids)})
        for j in range(5):
            held = np.array([folds[k] == j for k in ids])
            cf, cn, cl, cr = counts[~held].sum(0)
            opt, pred = policy(cf / cn, cl / cr)
            test = np.array([data[k][held].sum(0) for k in WIDTHS])
            actual = test[:, 0] / test[:, 1]
            chose = np.argmax(pred[0])
            detail.append(
                dict(
                    delta=delta,
                    fold=j,
                    n=held.sum(),
                    theory_length=opt[0],
                    chosen=WIDTHS[chose],
                    decode_best=WIDTHS[np.argmax(actual)],
                    elapsed_best=WIDTHS[np.argmin(test[:, 2])],
                    decode_efficiency=actual[chose] / actual.max(),
                    completion_efficiency=test[:, 2].min() / test[chose, 2],
                )
            )
    outcsv(out, "cost_width", table)
    outcsv(out, "cost_width_heldout", detail)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    metrics(a.raw, a.out)
