"""Follow-up on exact sampling with a 32-token buffer. Selection seed 17 excluded."""

import argparse
import json
from pathlib import Path

import numpy as np

from .inference import ci_diff, ci_ratio, ci_throughput, entries, outcsv, sample_index

SEEDS = (43, 109)
ORDER = ("dflash", "k64", "k32")


def get_rows(main, width, grades, short_grades):
    base = entries(main)
    short = entries(width)
    assert set(short) == {"hier_d0"}
    assert set(base) >= {"hier_d0", "direct_d0"}
    _, a, _ = base["hier_d0"]
    _, b, _ = short["hier_d0"]
    seed = a["args"]["seed"]
    assert seed in SEEDS
    assert a["args"]["temp"] == b["args"]["temp"] == 1 and b["args"]["short_buffer"]
    assert a["env"]["TINYML_HIER_BUFFER"] == "64"
    assert b["env"] == {**a["env"], "TINYML_HIER_BUFFER": "32"}
    assert b["argv"] == a["argv"]
    arms = {}
    for name, (summary, cfg, rows), folder in [
        ("dflash", base["direct_d0"], grades),
        ("k64", base["hier_d0"], grades),
        ("k32", short["hier_d0"], short_grades),
    ]:
        assert a["inputs"] == cfg["inputs"] and a["gpu"] == cfg["gpu"]
        assert cfg["args"]["seed"] == seed and cfg["args"]["temp"] == 1
        assert len(rows) == 464 and len({r["prompt_id"] for r in rows}) == 464
        g = json.loads((folder / ("qwen3-8b-" + cfg["args"]["arm"] + ".json")).read_text())
        assert g["source"] == summary["sha"]
        score = {r["prompt_id"]: int(r["pass"]) for r in g["samples"]}
        assert len(score) == 384
        for r in rows:
            assert (r["prompt_id"] in score) == (r["dataset"] != "chat")
            r["score"] = score.get(r["prompt_id"], 0)
        arms[name] = rows
    for same in zip(*arms.values(), strict=True):
        assert (
            len({(r["prompt_id"], r["cap"], r["prompt_tokens"], r["dataset"]) for r in same}) == 1
        )
    return seed, a["gpu"], arms


def compare(main, width, grades, short_grades, out):
    bundles = [get_rows(*group) for group in zip(main, width, grades, short_grades, strict=True)]
    assert tuple(row[0] for row in bundles) == SEEDS and len({r[1] for r in bundles}) == 1
    first = bundles[0][2]["dflash"]
    assert [x["prompt_id"] for x in first] == [x["prompt_id"] for x in bundles[1][2]["dflash"]]
    labels = np.array([r["dataset"] for r in first])
    incl = labels != "chat"
    idx = sample_index(labels)
    qaidx = sample_index(labels[incl])
    summary = []
    results = []
    for seeds in [(43,), (109,), SEEDS]:
        selection = [arms for s, _, arms in bundles if s in seeds]

        def pool(name, field, selection=selection):
            return np.sum([[r[field] for r in b[name]] for b in selection], axis=0)

        for method in ORDER:
            n = pool(method, "n")
            seconds = pool(method, "seconds")
            grade = pool(method, "score")[incl]
            count = 464 * len(seeds)
            total = float(seconds.sum())
            marker = "+".join(map(str, seeds))
            summary.append(
                dict(
                    seeds=marker,
                    method=method,
                    prompts=count,
                    seconds=total,
                    tps=n.sum() / total,
                    tau=(n.sum() - count) / pool(method, "checks").sum(),
                    tokens=int(n.sum()),
                    capped=int(pool(method, "cap_hit").sum()),
                    passes=int(grade.sum()),
                    graded=len(grade) * len(seeds),
                    speed_vs_direct=pool("dflash", "seconds").sum() / total,
                )
            )
            if method == "k32":
                for base in ("k64", "dflash"):
                    bn = pool(base, "n")
                    bs = pool(base, "seconds")
                    for key, val in (
                        ("speed", ci_ratio(bs, seconds, idx)),
                        ("throughput", ci_throughput(n, seconds, bn, bs, idx)),
                        (
                            "accuracy_delta_pp",
                            ci_diff(
                                100 * grade / len(seeds),
                                100 * pool(base, "score")[incl] / len(seeds),
                                qaidx,
                            ),
                        ),
                    ):
                        results.append(
                            dict(seeds=marker, arm=method, reference=base, metric=key, **val)
                        )
    outcsv(out, "width_sampling", summary)
    outcsv(out, "width_sampling_paired", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("main", "width", "grades", "short-grades"):
        p.add_argument("--" + field, type=Path, nargs=2, required=True)
    p.add_argument("--out", type=Path, required=True)
    compare(**vars(p.parse_args()))
