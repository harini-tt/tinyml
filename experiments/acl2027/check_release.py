"""Independent check of the public numeric files. Requires only Python 3.10+.

Usage: python check_release.py [path/to/analysis]
No model weights, network, GPU, text prompts or generated programs are used.
"""

from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import sys


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def close(x, y):
    assert math.isclose(float(x), float(y), rel_tol=1e-8, abs_tol=1e-10), (x, y)


def index(rows):
    result = defaultdict(dict)
    for r in rows:
        arm = r["arm"]
        key = int(r["prompt"]), int(r["seed"])
        assert key not in result[arm]
        result[arm][key] = r
    return result


def check_group(path, rows, count, seeds):
    methods = index(rows)
    expected = {(i, j) for i in range(count) for j in seeds}
    assert len(methods) == (8 if count == 464 else 4)
    ref = methods["bf16"]
    assert all(set(cases) == expected for cases in methods.values())
    summary = read(path / "summary.csv")
    assert {r["arm"] for r in summary} == methods.keys()
    assert len(summary) == len(methods) * (5 if count == 464 else 6)
    for cases in methods.values():
        for k, r in cases.items():
            fields = (
                "device",
                "task",
                "level",
                "cap",
                "prompt_tokens",
                "group",
                "temp",
            )
            assert all(r[f] == ref[k][f] for f in fields)
            assert 0 < float(r["seconds"]) < float("inf")
            assert 0 < int(r["generated"]) <= int(r["cap"])
            assert (r["task"] == "chat") == (r["correct"] == "")
            if count != 464 and r["correct"] == "1":
                assert r["closed_think"] == r["boxed"] == "1"
    for r in summary:
        task = r["task"]

        def take(x, task=task):
            return task == "all" or task == (
                x["task"] if count == 464 else "level" + x["level"]
            )

        def total(group, field, take=take):
            return math.fsum(float(x[field]) for x in group.values() if take(x))

        arm = methods[r["arm"]]
        a = [v for v in arm.values() if take(v)]
        n = total(arm, "generated")
        checks = total(arm, "checks")
        sec = total(arm, "seconds")
        grades = [int(v["correct"]) for v in a if v["correct"] != ""]
        for col, value in {
            "seconds": sec,
            "n": n,
            "checks": checks,
            "mean_tokens": n / len(a),
            "prompts": len(a) // len(seeds),
            "seeds": len(seeds),
            "tokens_per_s": n / sec,
            "speed_vs_bf16": total(ref, "seconds") / sec,
            "capped": total(arm, "cap_hit"),
            "graded": len(grades),
        }.items():
            close(r[col], value)
        if grades:
            close(r["passed"], sum(grades))
            close(r["pct_pass"], 100 * sum(grades) / len(grades))
        if checks:
            close(r["committed_per_check"], (n - len(a)) / checks)
    return methods


def check_kl(root, ref, seeds):
    entries = read(root / "diagnostics/kl_prompts.csv")
    assert len(entries) == 12 * 464 * len(seeds)
    totals = defaultdict(list)
    prompt = defaultdict(dict)
    for r in entries:
        k = (r["prompt_id"], r["seed"])
        method = r["method"]
        assert method not in prompt[k]
        val = float(r["forward_kl"])
        assert val >= -1e-10
        prompt[k][method] = val
        totals[method].append((val, int(r["n"])))
    assert len(prompt) == len(ref)
    for items in prompt.values():
        assert len(items) == 12
        close(items["d0.0"], 0)
        close(items["s0.0"], 0)
        for delta in ("0.25", "0.5", "1.0", "2.0"):
            assert items["s" + delta] <= items["shared_4bit"] + 1e-8
    n = sum(int(x["generated"]) for x in ref.values())
    checked = set()
    for row in read(root / "diagnostics/kl.csv"):
        if row["task"] != "all":
            continue
        method = row["method"]
        assert method not in checked
        checked.add(method)
        x = totals[method]
        assert len(x) == len(ref)
        assert sum(i[1] for i in x) == n
        kl = math.fsum(i[0] for i in x)
        close(row["forward_kl_per_sequence"], kl / len(ref))
        close(row["forward_kl_per_token"], kl / n)
    assert len(checked) == 12


def check(folder):
    assert __debug__, "Assertions must be enabled"
    q = read(folder / "requests.csv")
    assert Counter(r["study"] for r in q) == {
        "sample": 11136,
        "long": 2000,
        "reason": 512,
        "width": 928,
    }
    samples = {}
    for stage, name, n, seeds in [
        ("sample", "sampling", 464, [17, 43, 109]),
        ("long", "math", 500, [17]),
        ("reason", "reason", 128, [17]),
    ]:
        samples[stage] = check_group(
            folder / name, [r for r in q if r["study"] == stage], n, seeds
        )
    for k, v in samples["reason"]["bf16"].items():
        long = samples["long"]["bf16"][k]
        assert (long["prompt_tokens"], long["level"], long["cap"]) == (
            v["prompt_tokens"],
            v["level"],
            v["cap"],
        )
    a = index([r for r in q if r["study"] == "width"])
    assert set(a) == {"hier_d0"}
    short = a["hier_d0"]
    assert set(short) == {(i, s) for s in (43, 109) for i in range(464)}
    for k, r in short.items():
        ref = samples["sample"]["hier_d0"][k]
        assert all(
            r[f] == ref[f] for f in ("cap", "device", "task", "prompt_tokens", "temp")
        )
    check_kl(folder, samples["sample"]["bf16"], [17, 43, 109])
    print(
        "Verified 14,576 timed requests, paired panels and sequence KL on 1,392 BF16 histories."
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("analysis"))
