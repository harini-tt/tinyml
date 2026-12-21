"""Paired checks on the same 128 MATH-500 problems under two decoding policies.

Use this after the two independent 'inference measure --math' checks have
matched grade identities to generation records. Group methods by question
before resampling. Never compare time between two hardware assignments.
"""

import argparse
from pathlib import Path

import numpy as np

from .inference import ci_diff, outcsv, sample_index
from .panels import read

METHODS = ("bf16", "direct_d1", "replica_dflash", "hier_d1")


def grade_set(folder, ids, levels):
    rows = {}
    for name in METHODS:
        data = read(folder / (name + ".jsonl"))
        byid = {x["prompt_id"]: x for x in data}
        assert len(byid) == len(data) and set(byid) == set(ids)
        for pid in ids:
            row = byid[pid]
            assert row["level"] == levels[pid]
            assert len(row["token_sha256"]) == 64
            assert 0 < row["n"] <= 8192
            assert not row["cap_hit"] or row["n"] == 8192
            assert not row["correct"] or row["boxed"]
            assert not row["boxed"] or row["closed"]
        rows[name] = byid
    return rows


def paired(a, b, idx):
    a, b = np.array(a, dtype=int), np.array(b, dtype=int)
    return dict(
        a_only=int(np.sum(a > b)),
        b_only=int(np.sum(b > a)),
        both=int(np.sum((a == 1) & (b == 1))),
        **ci_diff(a * 100, b * 100, idx),
    )


def analyze(panel, greedy, recommended, out):
    p = read(panel)
    ids = [x["prompt_id"] for x in p]
    levels = {x["prompt_id"]: x["level"] for x in p}
    assert len(ids) == len(levels) == 500
    subset = ids[:128]
    g = grade_set(greedy, ids, levels)
    q = grade_set(recommended, subset, levels)
    summaries = []
    compares = []
    for series, bundle, keys in (
        ("greedy500", g, ids),
        ("greedy128", g, subset),
        ("sample128", q, subset),
    ):
        idx = sample_index([levels[pid] for pid in keys])
        for arm in METHODS:
            rows = [bundle[arm][k] for k in keys]
            table = {
                k: np.asarray([r[k] for r in rows])
                for k in ("closed", "boxed", "cap_hit", "correct", "n")
            }
            totals = {k: int(a.sum()) for k, a in table.items() if k != "n"}
            summaries.append(
                dict(
                    series=series,
                    arm=arm,
                    prompts=len(keys),
                    **totals,
                    capped_no_box=int((table["cap_hit"] & ~table["boxed"]).sum()),
                    capped_correct=int((table["cap_hit"] & table["correct"]).sum()),
                    mean_tokens=table["n"].mean(),
                    median_tokens=np.median(table["n"]),
                    accuracy=100 * table["correct"].mean(),
                    cap_pct=100 * table["cap_hit"].mean(),
                )
            )
            for metric in ("correct", "cap_hit", "boxed"):
                if arm == "hier_d1":
                    for baseline in METHODS[:-1]:
                        compares.append(
                            dict(
                                series=series,
                                metric=metric,
                                a=arm,
                                b=baseline,
                                n=len(keys),
                                **paired(
                                    table[metric], [bundle[baseline][k][metric] for k in keys], idx
                                ),
                            )
                        )
                if series == "sample128":
                    compares.append(
                        dict(
                            series="policy128",
                            metric=metric,
                            a=arm + "_sample",
                            b=arm + "_greedy",
                            n=len(keys),
                            **paired(table[metric], [g[arm][k][metric] for k in keys], idx),
                        )
                    )
    outcsv(out, "reasoning_completion", summaries)
    outcsv(out, "reasoning_discordance", compares)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for arg in ("panel", "greedy", "recommended", "out"):
        ap.add_argument("--" + arg, type=Path, required=True)
    analyze(**vars(ap.parse_args()))
