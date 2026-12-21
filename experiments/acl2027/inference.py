"""Prompt-paired inference for measured GPU outputs. Use one cluster per prompt.

The mean over multiple stochastic draws of one prompt is computed before
resampling. Each paired bootstrap therefore preserves within-prompt dependence.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from .panels import read, write
from .validate import validate

BOOT = 10000
BOOT_SEED = 20261221


def sample_index(labels, draws=BOOT):
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    gen = np.random.default_rng(BOOT_SEED)
    return np.hstack([gen.choice(v, size=(draws, len(v))) for k, v in sorted(groups.items())])


def ci_ratio(a, b, index):
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    assert len(x) == len(y) == index.shape[1] and y.min() >= 0 and y.sum() > 0
    denom = y[index].sum(1)
    # A bootstrap sample with no failures cannot identify cost per failure.
    # Suppress the interval if any draw is undefined; keep the observed ratio.
    if (denom == 0).any():
        return dict(estimate=float(x.sum() / y.sum()), lo=None, hi=None)
    sims = x[index].sum(1) / denom
    lo, hi = np.quantile(sims, [0.025, 0.975])
    return dict(estimate=float(x.sum() / y.sum()), lo=float(lo), hi=float(hi))


def ci_diff(a, b, index):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    return ci_ratio(a - b, np.ones_like(a), index)


def ci_throughput(tokens, seconds, base_tokens, base_seconds, index):
    """Paired ratio of pooled end-to-end token rates, including prefill."""
    values = []
    for data in (tokens, seconds, base_tokens, base_seconds):
        data = np.asarray(data, dtype=float)
        assert data.shape == (index.shape[1],) and np.all(np.isfinite(data) & (data > 0))
        values.append(np.r_[data.sum(), data[index].sum(1)])
    n, t, n0, t0 = values
    ratio = (n / t) / (n0 / t0)
    lo, hi = np.quantile(ratio[1:], [0.025, 0.975])
    return dict(estimate=float(ratio[0]), lo=float(lo), hi=float(hi))


def token_hash(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def outcsv(out, name, rows):
    assert len(rows) > 0
    out.mkdir(parents=True, exist_ok=True)
    with (out / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def entries(root):
    report = json.loads((root / "validated.json").read_text())
    assert report["complete"]
    output = {}
    for arm in report["results"]:
        key = arm["name"]
        path = root / key
        check = validate(path, root / "logs" / (key + ".txt"))
        for k, v in check.items():
            assert arm[k] == v, (path, k)
        config = json.loads((path / "configuration.json").read_text())
        assert config["gpu"] == report["gpu"]
        data = read(path / "records.jsonl")
        output[key] = (arm, config, data)
    return output


def decode(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    merged = defaultdict(list)
    for root in args.runs:
        for arm, (_, info, rows) in entries(root).items():
            assert info["args"]["panel"] == "math500"
            for row in rows:
                tokens = row["token_ids"]
                completion = tokenizer.decode(
                    tokens,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                merged[arm].append(
                    dict(
                        prompt_id=row["prompt_id"],
                        n=row["n"],
                        level=row["level"],
                        token_sha256=token_hash(tokens),
                        completion=completion,
                        cap_hit=row["cap_hit"],
                    )
                )
    args.out.mkdir(parents=True, exist_ok=True)
    for arm, rows in merged.items():
        assert len(rows) == len({r["prompt_id"] for r in rows})
        write(args.out / (arm + ".jsonl"), rows)
    print({k: len(v) for k, v in merged.items()})


def transfer(base, out):
    rows = []
    for name in ("qwen3-4b", "qwen3-8b", "llama31-8b", "gemma4-12b"):
        for d in ("0", "1"):
            maps = []
            for a in ("direct_d", "hier_d"):
                path = base / f"{name}-{a}{d}.json"
                maps.append({x["prompt_id"]: x for x in json.loads(path.read_text())["samples"]})
            dr, st = maps
            assert len(dr) == 384 and set(dr) == set(st)
            ids = sorted(dr)
            for ds in ("all", "gsm8k", "humaneval", "mbpp"):
                sub = [i for i in ids if ds == "all" or dr[i]["dataset"] == ds]
                x = np.array([st[i]["pass"] for i in sub], dtype=int)
                y = np.array([dr[i]["pass"] for i in sub], dtype=int)
                idx = sample_index([dr[i]["dataset"] for i in sub])
                detail = ci_diff(x * 100, y * 100, idx)
                rows.append(
                    dict(
                        model=name,
                        calibration=276 if name == "qwen3-8b" else 32,
                        delta=d,
                        dataset=ds,
                        n=len(sub),
                        steve=x.sum(),
                        direct=y.sum(),
                        wins=int((x > y).sum()),
                        losses=int((x < y).sum()),
                        **detail,
                    )
                )
            print(name, d, rows[-4])
    outcsv(out, "paired_transfer", rows)


def measured(args):
    assert len(args.runs) == len(args.grade) or (args.math and len(args.grade) == 1)
    records = defaultdict(dict)
    memory = []
    assigns = defaultdict(set)
    counts = Counter()
    for i, root in enumerate(args.runs):
        group = entries(root)
        gdir = args.grade[0] if args.math else args.grade[i]
        order = None
        for arm, (summary, info, rows) in group.items():
            cfg = info["args"]
            assert cfg["arm"] == arm
            assert cfg["panel"] == ("math500" if args.math else "standard")
            assert cfg["temp"] == ((0.6 if args.qwen_sampling else 0) if args.math else 1)
            current = [(r["prompt_id"], r["prompt_tokens"], r["cap"]) for r in rows]
            if order is not None:
                assert current == order
            order = current
            if args.math:
                grade_rows = read(gdir / (arm + ".jsonl"))
                answer = {x["prompt_id"]: x for x in grade_rows}
                assert len(answer) == len(grade_rows) == args.expected
                for r in rows:
                    grade = answer[r["prompt_id"]]
                    assert grade["token_sha256"] == token_hash(r["token_ids"])
                    assert all(grade[k] == r[k] for k in ("n", "level", "cap_hit"))
                grading = {k: v["correct"] for k, v in answer.items()}
            else:
                g = json.loads((gdir / f"qwen3-8b-{arm}.json").read_text())
                assert g["source"] == summary["sha"]
                grading = {x["prompt_id"]: x["pass"] for x in g["samples"]}
            counts[arm] += 1
            done = json.loads((root / arm / "complete.json").read_text())
            v = done["memory"]
            memory.append(
                dict(
                    root=root.name,
                    arm=arm,
                    temp=cfg["temp"],
                    seed=cfg["seed"],
                    baseline_mib=v["initial_mib"],
                    init_mib=v["peak_mib"]["init"],
                    warmup_mib=v["peak_mib"]["warmup"],
                    inference_mib=v["peak_mib"]["decode"],
                    max_mib=max(v["peak_mib"].values()),
                    sample_ms=v["period_ms"],
                )
            )
            for r in rows:
                x = r["prompt_id"]
                key = (x, cfg["seed"])
                assert key not in records[arm]
                assigns[key].add(info["gpu"])
                assert (x in grading) == (r["dataset"] != "chat")
                records[arm][key] = dict(row=r, correct=grading.get(x), gpu=info["gpu"])
    assert all(len(v) == 1 for v in assigns.values())
    keys = set(records["bf16"])
    assert all(set(v) == keys for v in records.values())
    prompts = sorted({k[0] for k in keys})
    seeds = sorted({k[1] for k in keys})
    assert len(prompts) * len(seeds) == len(keys)
    if not args.math:
        assert len(prompts) == 464
    assert args.expected == len(prompts)
    detailed = []
    intervals = []
    tasks = {x: records["bf16"][x, seeds[0]]["row"]["dataset"] for x in prompts}
    if args.math:
        tasks = {x: "level" + str(records["bf16"][x, seeds[0]]["row"]["level"]) for x in prompts}

    def subgroups(primaries):
        return ["all", *sorted(set(primaries.values()))]

    for task in subgroups(tasks):
        p = [k for k in prompts if task in ("all", tasks[k])]
        if not p:
            continue

        def pool(arm, field, p=p):
            return np.array([sum(records[arm][x, s]["row"][field] for s in seeds) for x in p])

        def score(arm, p=p):
            return np.array(
                [
                    np.mean([records[arm][x, s]["correct"] for s in seeds])
                    for x in p
                    if tasks[x] != "chat"
                ]
            )

        strata = [(tasks[x], tuple(records["bf16"][x, s]["gpu"] for s in seeds)) for x in p]
        index = sample_index(strata)
        scored = [v for x, v in zip(p, strata, strict=True) if tasks[x] != "chat"]
        quality_idx = sample_index(scored) if scored else None
        for arm in records:
            sec = pool(arm, "seconds")
            tok = pool(arm, "n")
            checks = pool(arm, "checks")
            rates = score(arm)
            answers = len(p) * len(seeds)
            detailed.append(
                dict(
                    task=task,
                    arm=arm,
                    prompts=len(p),
                    seeds=len(seeds),
                    seconds=sec.sum(),
                    n=tok.sum(),
                    tokens_per_s=tok.sum() / sec.sum(),
                    speed_vs_bf16=pool("bf16", "seconds").sum() / sec.sum(),
                    mean_tokens=tok.sum() / answers,
                    checks=checks.sum(),
                    committed_per_check=(tok.sum() - answers) / checks.sum()
                    if checks.sum()
                    else "",
                    capped=pool(arm, "cap_hit").sum(),
                    passed=round(rates.sum() * len(seeds)) if scored else "",
                    graded=len(rates) * len(seeds),
                    pct_pass=100 * rates.mean() if scored else "",
                )
            )
            for base in [
                "bf16",
                "direct_d0",
                "direct_d05",
                "direct_d1",
                "replica_dflash",
            ]:
                if base not in records or base == arm:
                    continue
                if not arm.startswith("hier") and base != "bf16":
                    continue

                def push(metric, v, task=task, arm=arm, base=base):
                    intervals.append(
                        dict(task=task, method=arm, reference=base, metric=metric, **v)
                    )

                push("completion_speedup", ci_ratio(pool(base, "seconds"), sec, index))
                push("output_length_ratio", ci_ratio(tok, pool(base, "n"), index))
                push(
                    "throughput_ratio",
                    ci_throughput(tok, sec, pool(base, "n"), pool(base, "seconds"), index),
                )
                push(
                    "cap_delta_pp",
                    ci_diff(
                        100 * pool(arm, "cap_hit") / len(seeds),
                        100 * pool(base, "cap_hit") / len(seeds),
                        index,
                    ),
                )
                if scored:
                    push(
                        "accuracy_delta_pp",
                        ci_diff(rates * 100, score(base) * 100, quality_idx),
                    )
    outcsv(args.out, "summary", detailed)
    outcsv(args.out, "paired", intervals)
    outcsv(args.out, "vram", memory)
    print("Paired", len(prompts), "prompts and", len(seeds), "seeds per prompt.", counts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=("transfer", "measure", "decode"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+")
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--math", action="store_true")
    ap.add_argument("--qwen-sampling", action="store_true")
    ap.add_argument("--grade", type=Path, nargs="+")
    ap.add_argument("--expected", type=int, default=464)
    a = ap.parse_args()
    if a.task == "transfer":
        transfer(a.grade[0], a.out)
    elif a.task == "decode":
        decode(a)
    else:
        measured(a)
