"""Recompute scaling, DDTree and cross-size intervals from the released request records."""
from collections import defaultdict
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
TASKS = dict(gsm8k=128, humaneval=128, mbpp=128, chat=80)
SIZES = (4, 8, 14, 32)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check(row, **values):
    for field, value in values.items():
        if value == "":
            assert row[field] == "", row
        else:
            np.testing.assert_allclose(float(row[field]), value, rtol=1e-9, atol=1e-10,
                                       err_msg=f"{field} in {row}")


def interval(row, key, x, suffix=""):
    lo, hi = np.quantile(x[1:], [.025, .975])
    check(row, **{key + suffix: x[0], key + "_lo": lo, key + "_hi": hi})


def audit(study):
    scale = study == "scaling"
    directory = ROOT / study / "analysis"
    prefix = "" if scale else "qwen3-8b-"
    records = read(directory / (prefix + "requests.csv"))
    summary = read(directory / (prefix + "summary.csv"))
    pairs = read(directory / (prefix + "paired.csv"))
    extensions = {} if scale else {
        (r["arm"], r["prompt_id"]): int(r["extended"])
        for r in read(directory / "extensions.csv")
    }
    data = defaultdict(dict)
    for row in records:
        bucket = data[row["model"], row["arm"]]
        key = row["prompt_id"]
        assert key not in bucket and float(row["seconds"]) > 0
        assert (row["passed"] == "") == (row["dataset"] == "chat")
        assert len(row["output_sha256"]) == 64
        bucket[key] = row
    assert len(data) == (16 if scale else 4)
    first = next(iter(data.values()))
    assert all(list(arm) == list(first) for arm in data.values())
    assert all(r["dataset"] == first[k]["dataset"] for arm in data.values() for k, r in arm.items())
    groups = {ds: [k for k, r in first.items() if r["dataset"] == ds] for ds in TASKS}
    assert {k: len(v) for k, v in groups.items()} == TASKS and len(first) == 464
    cases = {"all": list(TASKS), "graded": list(TASKS)[:-1], **{d: [d] for d in TASKS}}
    assert len(summary) == len(data) * len(cases)
    assert len(pairs) == (8 if scale else 4) * len(cases)
    for subset, tasks in cases.items():
        ids = [k for ds in tasks for k in groups[ds]]
        ng = sum(TASKS[ds] for ds in tasks if ds != "chat")
        rng = np.random.default_rng(1729)
        # A single stratified draw carries through all decoders and sizes.
        weights = np.concatenate([
            rng.multinomial(n, np.full(n, 1 / n), size=20000).astype(np.float32)
            for n in (TASKS[ds] for ds in tasks)
        ], axis=1)
        stats = {}
        for r in summary:
            if r["subset"] != subset:
                continue
            a = r["model"], r["arm"]
            rows = [data[a][k] for k in ids]
            m = np.array([[x["seconds"], x["n"], x["checks"], x["passed"] or 0]
                          for x in rows], dtype=float)
            t, n, c, g = m.sum(axis=0)
            check(r, prompts=len(ids), seconds=t, tokens=n, tokens_per_sec=n/t,
                  checks=c, committed_per_check=(n-len(ids))/c, passed=g if ng else "",
                  graded=ng, capped=sum(int(x["cap_hit"]) for x in rows))
            if r["extension_pct"]:
                check(r, extension_pct=100*sum(extensions[a[1], i] for i in ids)/c)
            stats[a] = np.vstack([m.sum(axis=0), weights @ m]).T
        for r in pairs:
            if r["subset"] != subset:
                continue
            a = r["model"], r["numerator"]
            b = r["model"], r["baseline"]
            ta, na, ca, ga = stats[a]
            tb, nb, cb, gb = stats[b]
            check(r, prompts=len(ids), identical=sum(
                data[a][i]["output_sha256"] == data[b][i]["output_sha256"] for i in ids))
            interval(r, "completion", tb/ta)
            interval(r, "throughput", (na/ta)/(nb/tb))
            interval(r, "check_reduction", 1-ca/cb)
            interval(r, "output_ratio", na/nb)
            if ng:
                interval(r, "delta_pp", 100*(ga-gb)/ng)
            if subset == "all":
                print(a, "vs", b[1], "%.3fx [%.3f, %.3f]" % (
                    (tb/ta)[0], *np.quantile((tb/ta)[1:], [.025, .975])))
        if scale and subset in ("all", "graded", "chat"):
            def ratios(size, delta):
                name = f"qwen3-{size}b"
                t, n, c, _ = stats[name, "hier_d" + delta]
                u, m, e, _ = stats[name, "direct_d" + delta]
                return dict(completion=u/t, rate=(n/t)/(m/u),
                            cost_per_check_ratio=(t/c)/(u/e), check_ratio=e/c)

            contrasts = read(directory / "size-contrasts.csv")
            assert len(contrasts) == 30
            for r in contrasts:
                if r["subset"] != ("pooled" if subset == "all" else subset):
                    continue
                small = ratios(r["from_B"], r["slack"])
                large = ratios(r["to_B"], r["slack"])
                for metric in small:
                    interval(r, metric, large[metric]/small[metric], "_factor")
    if scale:
        extras = read(directory / "gsm8k-format-rows.csv")
        for r in read(directory / "gsm8k-format.csv"):
            arm = data[f"qwen3-{r['model']}b", r["arm"]]
            subset = [s for s in extras if s["arm"] == r["arm"] and s["model"] == r["model"]]
            assert all(arm[x["prompt_id"]]["passed"] == "0" for x in subset)
            added = sum(int(s["correct"]) for s in subset)
            strict = sum(int(arm[i]["passed"]) for i in groups["gsm8k"])
            check(r, strict=strict, additional_parseable=len(subset), additional_correct=added,
                  with_delimiters=strict+added)
    print(f"Verified {len(records)} requests, {len(summary)} summaries, {len(pairs)} pairs.")
    return list(first)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so record checks are enabled.")
    scaling = audit("scaling")
    tree = audit("ddtree")
    assert scaling == tree
