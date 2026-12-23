"""Independent paired prompt bootstrap from numeric per-response records.

For example, python3 check_intervals.py analysis/primary analysis/transfer.
Uses only Python and NumPy. This is an optional, slower check than evidence_check.py.
"""
import csv
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np

N = 10000
KEY = 20261223


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def construct_draws(ordered, task):
    # Each row is a prompt multiplicity vector. The bootstrap uses the same
    # copies for every proposal variant and every draw from the same prompt.
    weights = np.zeros((N, len(ordered)), dtype=np.float64)
    rng = np.random.default_rng(KEY)
    for group in sorted({task[i] for i in ordered}):
        which = [k for k, pid in enumerate(ordered) if task[pid] == group]
        weights[:, which] = rng.multinomial(
            len(which), np.repeat(1 / len(which), len(which)), size=N
        )
    assert np.all(weights.sum(axis=1) == len(ordered))
    return weights / len(ordered)


def value(m, g, k):
    if k in g:
        return g[k]
    if k == "tps":
        return g["tokens"] / g["seconds"]
    if k in ("tau", "decode_tau"):
        return (g["tokens"] - int(k == "decode_tau")) / g["checks"]
    if k == "outside_mass":
        return g["outside"] / g["ref_n"]
    if k == "stop_abs_per_token":
        return g["stop_abs"] / g["ref_n"]
    raise KeyError((m, k))


def check(path):
    data = read_csv(path / "per_prompt.csv")
    results = read_csv(path / "paired.csv")
    wanted = defaultdict(list)
    for r in results:
        wanted[r["model"],r["task"]].append(r)
    checked = 0
    fields = {"accuracy","cap","seconds","tokens","checks","kl","outside","ref_n",
              "stop_abs","switch","share_open","max_log_ratio","sample_kl"}
    for (model, taskname), queries in sorted(wanted.items()):
        prompt_task = {}
        data_by_method = defaultdict(lambda: defaultdict(dict))
        for r in data:
            if r["model"] != model:
                continue
            if taskname == "graded":
                if r["task"] in ("chat","alpaca"):
                    continue
            elif taskname not in ("all",r["task"]):
                continue
            pid, seed = r["prompt_id"], int(r["seed"])
            assert prompt_task.setdefault(pid, r["task"]) == r["task"]
            lines = data_by_method[r["method"]][pid]
            assert seed not in lines
            lines[seed] = r
        keys = sorted(prompt_task)
        weights = construct_draws(keys, prompt_task)
        draws = {}
        seeds = {}
        for m, answers in data_by_method.items():
            assert sorted(answers) == keys
            ss = sorted(answers[keys[0]])
            assert all(sorted(v) == ss for v in answers.values())
            seeds[m] = "/".join(map(str,ss))
            columns = sorted(f for f in fields if all(
                r.get(f) for v in answers.values() for r in v.values()
            ))
            if not columns:
                continue
            # First form one mean for each prompt, then apply the same
            # stratified weights to every column in one matrix product.
            x = np.array([[[float(answers[i][s][f]) for f in columns]
                           for s in ss] for i in keys]).mean(axis=1)
            y = weights @ x
            draws[m] = {k: v for k, v in zip(columns, y.T)}
        for r in queries:
            m, ref, metric = r["method"], r["ref"], r["metric"]
            a = draws[m]
            assert int(r["prompts"]) == len(keys) and r["seed_set"] == seeds[m]
            if ref == "self":
                values = value(m, a, metric)
            else:
                assert seeds[ref] == seeds[m]
                b = draws[ref]
                if metric == "speed":
                    values = b["seconds"] / a["seconds"]
                elif metric == "kl_diff":
                    values = a["kl"] - b["kl"]
                elif metric.endswith("_pp"):
                    f = metric[:-3]
                    values = 100. * (a[f] - b[f])
                else:
                    assert metric.endswith("_ratio")
                    f = "tokens" if metric == "length_ratio" else metric[:-6]
                    values = value(m, a, f) / value(ref, b, f)
            # Order statistics and linear interpolation for 2.5% and 97.5%.
            quant = (N-1) * np.array([.025, .975])
            idx = np.floor(quant).astype(int)
            ordered = np.partition(values, np.r_[idx, idx+1])
            observed = ordered[idx]*(1-(quant-idx)) + ordered[idx+1]*(quant-idx)
            expected = np.array([float(r["lo"]), float(r["hi"])])
            if not np.allclose(observed, expected, atol=1e-8, rtol=1e-9):
                raise AssertionError((path.name, model, taskname, m, ref, metric,
                                      observed, expected))
            checked += 1
    print(path.name, checked, "paired intervals reproduced", flush=True)
    return checked


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    paths = [Path(p) for p in sys.argv[1:]] or [Path("analysis") / name for name in
        ("primary", "challenge43", "sensitivity43", "challenges", "nested", "nucleus", "transfer")]
    print(sum(check(path) for path in paths), "total intervals checked")
