"""Link recorded verification gaps to a separate BF16 full-trajectory replay.

The guarantee uses the decoding logits. A later replay can change numerical
values at the identical prefix. Retain counts of each kind of crossing.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .diagnostics import selected
from .inference import ci_ratio, outcsv, sample_index
from .survival import load, rows


def compare(raw, replay, out):
    timed = {
        r["prompt_id"]: r["token_ids"]
        for r in rows(raw / "exp3_delta_c/hier_k64_d1/records.jsonl")
    }
    traces = load(raw, "exp3_delta_c", "hier_k64_d1", 64)
    # The first token is from BF16 prefill. Every correction has zero gap.
    previous = defaultdict(lambda: [0.0])
    for t in traces:
        assert t["delta"] == 1
        accepted = t["accepted"]
        previous[t["pid"]].extend(t["gaps"][:accepted])
        if accepted < t["drafted"]:
            previous[t["pid"]].append(0.0)
    assert set(previous) == set(timed)
    assert all(0 <= g <= 1 for v in previous.values() for g in v)
    pairs = Counter()
    byid = defaultdict(dict)
    for arm, _, items in selected(replay):
        for r, checks in items:
            pid = r["prompt_id"]
            y = [v for c in checks for v in c["gaps"]]
            assert len(y) == r["n"] == len(r["token_ids"])
            assert arm not in byid[pid]
            byid[pid][arm] = (r["dataset"], len(y), sum(y), sum(g > 1 for g in y))
            if arm == "hier_d1":
                assert r["token_ids"] == timed[pid]
                assert len(y) == len(previous[pid])
                for a, b in zip(previous[pid], y, strict=True):
                    if b > 1:
                        pairs[a, b] += 1
    assert set(byid) == set(timed) and len(timed) == 464
    outcsv(
        out,
        "greedy_rescore",
        [
            dict(generation_gap=a, replay_gap=b, tokens=n)
            for (a, b), n in sorted(pairs.items())
        ]
        or [dict(generation_gap=None, replay_gap=None, tokens=0)],
    )
    arms = ("bf16", "direct_d1", "hier_d1", "replica_dflash")
    tags = sorted(timed)
    assert all(
        set(byid[k]) == set(arms) and len({v[0] for v in byid[k].values()}) == 1
        for k in tags
    )
    idx = sample_index([byid[k]["bf16"][0] for k in tags])
    # Prompt-weighted contrast complements the token-weighted primary result.
    # Each method is evaluated on its own prefix, so the denominators differ.
    means = {a: np.array([byid[k][a][2] / byid[k][a][1] for k in tags]) for a in arms}
    contrasts = []
    for a in arms:
        if a == "hier_d1":
            continue
        contrasts.append(
            dict(
                method="hier_d1",
                reference=a,
                **ci_ratio(means["hier_d1"] - means[a], np.ones(len(tags)), idx),
            )
        )
    outcsv(out, "greedy_prompt_difference", contrasts)
    print(
        "Matched",
        len(timed),
        "prompts",
        sum(map(len, previous.values())),
        "tokens",
        sum(pairs.values()),
        "above one nat on separate replay",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("raw", "replay", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    args = p.parse_args()
    compare(args.raw, args.replay, args.out)
