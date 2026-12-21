"""Recompute fixed-cap survival, counterfactual rescue, and out-of-fold predictions.

Usage: python experiments/acl2027/survival.py RAW RESULTS
R is the number of *first* rejections, not the number of discarded tokens.
The prompt determines the fold, including when scoring a different buffer cap.
"""

from collections import defaultdict
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np

if __package__:
    from .fetch_archive import DELTA_RUNS, WIDTHS
else:
    from fetch_archive import DELTA_RUNS, WIDTHS

PANEL = "e68e4977b32fbbe382eb0dca34c999e6138664a22a7f5b94fcb3b90b6d3b27ed"
N = 464
THRESHOLDS = [0.0, 0.0001, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def rows(file):
    return [json.loads(line) for line in file.open()]


def write(dest, name, values):
    with (dest / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=values[0].keys())
        w.writeheader()
        w.writerows(values)


def accepted(c, t):
    return next(
        (
            i
            for i, (equal, stop, gap) in enumerate(
                zip(c["argmax_matches"], c["stop_mismatches"], c["gaps"], strict=True)
            )
            if not equal and (not t or stop or gap > t)
        ),
        c["drafted"],
    )


def load(raw, study, name, cap):
    path = raw / study / "traces" / name
    traced = rows(path / "records.jsonl")
    timed = rows(raw / study / name / "records.jsonl")
    assert len(timed) == len(traced) == N
    assert len(set(x["prompt_id"] for x in timed)) == N
    tmap = {r["request_id"]: r for r in traced}
    grouped = defaultdict(list)
    for c in rows(path / "trace.jsonl"):
        if c["request"] in tmap:  # warmups don't appear in timed prompt rows
            grouped[c["request"]].append(c)
    result = []
    for x, y in zip(traced, timed, strict=True):
        assert x["prompt_id"] == y["prompt_id"] and x["token_ids"] == y["token_ids"]
        assert x["manifest_sha256"] == y["manifest_sha256"] == PANEL
        assert x["status"] == y["status"] == "ok" and not x["backend"]["synthetic"]
        pid = x["prompt_id"]
        replay = []
        for c in grouped[x["request_id"]]:
            a = c["accepted"]
            d = c["drafted"]
            assert 0 < d <= cap and len(c["draft_ids"]) == len(c["gaps"]) == sum(c["round_tokens"]) == d
            assert c["start"] == x["prompt_tokens"] + len(replay)
            assert accepted(c, c["delta"]) == a and c["committed"] == len(c["emitted"]) == min(a + 1, d)
            assert c["emitted"][:a] == c["draft_ids"][:a]
            assert a == d or c["emitted"][-1] != c["draft_ids"][a]
            replay.extend(c["emitted"])
            c["pid"] = pid
            c["ds"] = x["dataset"]
            result.append(c)
        assert x["token_ids"][1:] == replay
    return result


def expected(l, q):
    if q == 0:
        return np.asarray(l, dtype=float)
    if q == 1:
        return np.zeros_like(l, dtype=float)
    return (1 - q) * (-np.expm1(np.log1p(-q) * np.asarray(l))) / q


def arrays(data):
    return tuple(np.array([c[key] for c in data]) for key in ("drafted", "accepted", "fold"))


def fit(data):
    l, a, f = arrays(data)
    fail = a < l
    reached = a + fail
    return [(fail[f != j].sum() / reached[f != j].sum()) for j in range(5)]


def stats(data, cap, ref):
    l, a, f = arrays(data)
    fail = a < l
    reached = a + fail
    q = fail.sum() / reached.sum()
    pred = sum(expected(l[f == j], ref[j]).sum() for j in range(5)) / l.sum()
    return dict(
        delta=data[0]["delta"],
        cap=cap,
        buffers=len(a),
        submitted=l.sum(),
        accepted=a.sum(),
        reached=reached.sum(),
        rejections=fail.sum(),
        hazard_pct=q * 100,
        mean_length=l.mean(),
        discarded_per_rejection=(l - a).sum() / fail.sum(),
        whole_buffers_pct=100 * (a == l).mean(),
        actual_pct=100 * a.sum() / l.sum(),
        geometric_cap_pct=100 * expected(cap, q) / cap,
        geometric_length_pct=100 * expected(l, q).sum() / l.sum(),
        cv_pred_pct=100 * pred,
        abs_error_pp=100 * abs(pred - a.sum() / l.sum()),
        tau=reached.mean(),
    )


def foldify(data, folds):
    for c in data:
        c["fold"] = folds[c["pid"]]


def hazards(data):
    for left, right in [(1, 8), (9, 16), (17, 32), (33, 48), (49, 64)]:
        n = r = 0
        for c in data:
            n += max(0, min(right, c["committed"]) - left + 1)
            r += int(c["accepted"] < c["drafted"] and left <= c["committed"] <= right)
        yield dict(
            delta=data[0]["delta"], start=left, end=right, events=r, risk=n, hazard_pct=100 * r / n
        )


def pointwise(data):
    # No extrapolation past the first rejection. Corrections have gap zero.
    sums = defaultdict(lambda: np.zeros(9))
    for c in data:
        a = c["accepted"]
        d = c["drafted"]
        g = np.array(c["gaps"])
        assert np.isfinite(g).all() and min(g) >= 0 and np.all(g[:a] <= c["delta"])
        for k in ("all", c["ds"]):
            sums[k] += [
                c["committed"],
                g[:a].sum(),
                g[: c["committed"]].sum(),
                (g[:a] > 0.25).sum(),
                (g[: c["committed"]] > 0.25).sum(),
                (g[:a] > 0).sum(),
                a < d,
                int(a < d and c["stop_mismatches"][a]),
                int(a < d and g[a] == 0),
            ]
    for k, (n, s, b, large, blarge, nonzero, r, stop, ties) in sums.items():
        yield dict(
            delta=data[0]["delta"],
            task=k,
            positions=int(n),
            gap_nats=s / n,
            same_prefix_replica_gap_nats=b / n,
            large_pct=100 * large / n,
            replica_large_pct=100 * blarge / n,
            positive_pct=100 * nonzero / n,
            corrected=int(r),
            stops=int(stop),
            zero_gap_rejections=int(ties),
        )


def main(raw, out):
    assert __debug__, "Run without -O so that audit assertions run"
    out.mkdir(parents=True, exist_ok=True)
    for f, sha in json.loads((raw / "sha256.json").read_text()).items():
        assert hashlib.sha256((raw / f).read_bytes()).hexdigest() == sha
    folds = {}
    base = rows(raw / "exp2_std_table1/bf16/records.jsonl")
    for task in sorted({r["dataset"] for r in base}):
        ids = sorted(
            [r["prompt_id"] for r in base if r["dataset"] == task],
            key=lambda x: hashlib.sha256(("STEVE-ACLV1-" + x).encode()).digest(),
        )
        folds.update({pid: i % 5 for i, pid in enumerate(ids)})
    assert len(folds) == N
    stats64 = []
    perband = []
    local = []
    frozen = []
    train = {}
    for suffix, deltas in DELTA_RUNS.items():
        for tag in deltas:
            data = load(raw, "exp3_delta_" + suffix, "hier_k64_d" + tag, 64)
            d = data[0]["delta"]
            foldify(data, folds)
            train[d] = fit(data)
            stats64.append(stats(data, 64, train[d]))
            perband.extend(hazards(data))
            local.extend(pointwise(data))
            if d in (0, 1):
                # Same candidate buffers under multiple rules, not new generations.
                for t in THRESHOLDS:
                    a = np.array([accepted(c, t) for c in data])
                    lens = np.array([c["drafted"] for c in data])
                    frozen.append(
                        dict(
                            source_delta=d,
                            replay_delta=t,
                            buffers=len(data),
                            submitted=sum(lens),
                            accepted=sum(a),
                            accepted_share_pct=100 * sum(a) / sum(lens),
                            whole_buffer_pct=100 * (a == lens).mean(),
                        )
                    )
    assert list(train) == THRESHOLDS
    write(out, "slack_survival", stats64)
    write(out, "hazard_bands", perband)
    write(out, "local_guarantee", local)
    write(out, "fixed_buffer_replay", frozen)
    caps = []
    for d in (0, 1):
        for k in WIDTHS:
            data = load(raw, f"exp4_k_d{d}", f"hier_k{k}_d{d}", k)
            foldify(data, folds)
            caps.append(stats(data, k, train[d]))
    write(out, "width_transfer", caps)
    for r in stats64[::6] + caps:
        print(
            "delta=%g K=%3d q=%.3f%% obs=%.2f%% cv=%.2f%%"
            % tuple(r[key] for key in ("delta", "cap", "hazard_pct", "actual_pct", "cv_pred_pct"))
        )
    print("MAE in pp, unseen widths", np.mean([v["abs_error_pp"] for v in caps if v["cap"] != 64]))
    print("Audited", sum(x["buffers"] for x in stats64 + caps), "buffers")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
