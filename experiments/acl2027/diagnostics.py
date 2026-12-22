"""Analyze first-rejection traces and teacher forcing, separately from timings."""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from .panels import read
from .inference import ci_ratio, entries, outcsv, sample_index


def selected(root):
    group = entries(root)
    for arm, (_, config, rows) in group.items():
        byid = {r["rid"]: r for r in rows}
        traces = defaultdict(list)
        for tr in read(root / arm / "diagnostics.jsonl"):
            rid = tr["rid"]
            if rid in byid:
                traces[rid].append(tr)
            else:
                assert rid in ("warmup0", "warmup1")
        yield arm, config, [(r, traces[r["rid"]]) for r in rows]


def screen(root, out):
    table = []
    prompt_rows = []
    contrast = []
    transitions = []
    for arm, cfg, items in selected(root):
        assert cfg["args"]["screen"]
        eos = set(cfg["eos"])
        assert eos
        delta = float(cfg["env"]["TINYML_HIER_DELTA"])
        people = defaultdict(list)
        for r, trs in items:
            for tr in trs:
                n = min(tr["accepted"] + 1, len(tr["replica"]))
                for j, (raw, rep, best, x, y) in enumerate(
                    zip(
                        tr["raw"],
                        tr["replica"],
                        tr["target"],
                        tr["raw_gap"],
                        tr["replica_gap"],
                        strict=True,
                    )
                ):
                    if raw < 0:
                        continue

                    def fail(token, gap, best=best, delta=delta, eos=eos):
                        return token != best and (
                            token in eos or best in eos or gap > delta or delta == 0
                        )

                    if j < n:
                        assert fail(rep, y) == (j == tr["accepted"])
                    people[r["prompt_id"]].append(
                        (
                            r["dataset"],
                            j < n,
                            raw != rep,
                            x,
                            y,
                            fail(raw, x),
                            fail(rep, y),
                            raw != best,
                            rep != best,
                            raw in eos or rep in eos or best in eos,
                            fail(raw, x, delta=1),
                            fail(rep, y, delta=1),
                        )
                    )
        tasks = sorted({row["dataset"] for row, _ in items})
        if cfg["args"]["panel"] == "standard":
            assert set(tasks) == {"gsm8k", "humaneval", "mbpp", "chat"}
        for use in ("reached", "all_submitted"):
            for task in ("all", *tasks):
                grouped = []
                for pid, rows in sorted(people.items()):
                    subset = [
                        z
                        for z in rows
                        if (task == "all" or z[0] == task)
                        and (use == "all_submitted" or z[1])
                    ]
                    if not subset:
                        continue
                    ar = np.array([z[2:] for z in subset], float)
                    grouped.append((pid, subset[0][0], ar))
                pop = np.vstack([x for _, _, x in grouped])
                idx = sample_index([t for _, t, _ in grouped])
                counts = np.array([len(x) for _, _, x in grouped])
                sums = np.array([x.sum(0) for _, _, x in grouped])
                subkey = dict(arm=arm, selection=use, task=task)
                raw_f, rep_f = pop[:, 8].astype(bool), pop[:, 9].astype(bool)
                assert (pop[:, 8:10] <= pop[:, 5:7]).all()
                both = int((raw_f & rep_f).sum())
                transitions.append(
                    dict(
                        **subkey,
                        n=len(pop),
                        both_pass=int((~raw_f & ~rep_f).sum()),
                        fixed=int((raw_f & ~rep_f).sum()),
                        induced=int((~raw_f & rep_f).sum()),
                        both_fail=both,
                        better=int((pop[:, 2] < pop[:, 1]).sum()),
                        worse=int((pop[:, 2] > pop[:, 1]).sum()),
                    )
                )
                for label, cols in [("raw", (1, 3, 5)), ("screened", (2, 4, 6))]:
                    col, fail, miss = cols
                    gap = pop[:, col]
                    # Compare at one nat on fixed prefixes from each policy.
                    # Only disagreements with the BF16 argmax enter the denominator.
                    disagreements = sums[:, miss]
                    waived = disagreements - sums[:, miss + 3]
                    rescue = (
                        ci_ratio(100 * waived, disagreements, idx)
                        if disagreements.sum()
                        else {}
                    )
                    table.append(
                        dict(
                            **subkey,
                            method=label,
                            n=len(pop),
                            changed=int(pop[:, 0].sum()),
                            gap_nats=np.mean(gap),
                            p95=np.percentile(gap, 95),
                            p99=np.percentile(gap, 99),
                            above_025_pct=100 * np.mean(gap > 0.25),
                            above_one_pct=100 * np.mean(gap > 1.0),
                            reject_pct=100 * np.mean(pop[:, fail]),
                            argmax_miss_pct=100 * np.mean(pop[:, miss]),
                            argmax_misses=int(disagreements.sum()),
                            kept_at_one_nat=int(waived.sum()),
                            kept_of_misses_pct=rescue.get("estimate"),
                            kept_lo=rescue.get("lo"),
                            kept_hi=rescue.get("hi"),
                            stop_positions=int(pop[:, 7].sum()),
                        )
                    )
                for metric, c1, c2, factor in [
                    ("excess_gap_nats", 1, 2, 1.0),
                    ("rejection_pp", 3, 4, 100.0),
                    ("miss_pp", 5, 6, 100.0),
                ]:
                    result = ci_ratio((sums[:, c2] - sums[:, c1]) * factor, counts, idx)
                    contrast.append(dict(**subkey, metric=metric, **result))
                if task == "all":
                    for (pid, ds, arr), ss in zip(grouped, sums, strict=True):
                        prompt_rows.append(
                            dict(
                                arm=arm,
                                selection=use,
                                prompt_id=pid,
                                dataset=ds,
                                n=len(arr),
                                raw_gap=ss[1],
                                screened_gap=ss[2],
                                raw_reject=ss[3],
                                screened_reject=ss[4],
                            )
                        )
    outcsv(out, "screen", table)
    outcsv(out, "paired_screen", contrast)
    outcsv(out, "screen_prompts", prompt_rows)
    outcsv(out, "screen_transitions_at_one_nat", transitions)


def full_greedy(root, out):
    table = []
    prompt_rows = []
    for arm, cfg, items in selected(root):
        assert cfg["args"]["teacher"] and not cfg["args"]["kl"]
        for ds in ("all", "gsm8k", "humaneval", "mbpp", "chat"):
            byprompt = []
            labels = []
            for row, traces in items:
                if ds != "all" and ds != row["dataset"]:
                    continue
                g = np.array([v for t in traces for v in t["gaps"]])
                miss = np.array([v for t in traces for v in t["argmax_miss"]])
                assert len(g) == len(miss) == row["n"]
                byprompt.append(g)
                labels.append(row["dataset"])
                if ds == "all":
                    prompt_rows.append(
                        dict(
                            arm=arm,
                            prompt_id=row["prompt_id"],
                            dataset=row["dataset"],
                            n=len(g),
                            sum_gap=g.sum(),
                            over_one=int((g > 1.0).sum()),
                            over_quarter=int((g > 0.25).sum()),
                            argmax_miss=int(miss.sum()),
                        )
                    )
            allg = np.concatenate(byprompt)
            idx = sample_index(labels)
            c = ci_ratio([g.sum() for g in byprompt], [len(g) for g in byprompt], idx)
            table.append(
                dict(
                    arm=arm,
                    task=ds,
                    prompts=len(labels),
                    tokens=len(allg),
                    mean_gap=c["estimate"],
                    lo=c["lo"],
                    hi=c["hi"],
                    p99=np.percentile(allg, 99),
                    above_one_pct=np.mean(allg > 1.0) * 100,
                    above_quarter_pct=np.mean(allg > 0.25) * 100,
                    prompt_mean_gap=np.mean([g.mean() for g in byprompt]),
                    sequences_over_one=sum(bool((g > 1.0).any()) for g in byprompt),
                )
            )
    outcsv(out, "greedy_replay", table)
    outcsv(out, "greedy_prompts", prompt_rows)


def retention_bounds(tv, kl, lengths, delta):
    """Check the coupling / bounded likelihood ratio result per replayed path.

    Arrays contain sums on BF16 histories, before pooling over prompts.
    TV(p,s) is exactly the gain in local overlap with the proposal law.
    """
    tv, kl, lengths = [np.asarray(x, dtype=float) for x in (tv, kl, lengths)]
    assert tv.shape == kl.shape == lengths.shape
    assert np.all(np.isfinite(tv) & np.isfinite(kl) & (lengths > 0))
    assert delta >= 0 and np.all(tv >= 0)
    eps = 1e-9 * lengths
    assert np.all(2 * tv**2 / lengths <= kl + eps)
    assert np.all(kl <= delta * tv + eps)
    assert np.all(tv <= np.tanh(delta / 2) * lengths + eps)
    mean_m = tv.sum() / lengths.sum()
    return dict(
        gain_pp=100 * mean_m,
        lower_per_token=2 * mean_m**2,
        measured_per_token=kl.sum() / lengths.sum(),
        upper_per_token=delta * mean_m,
        worst_per_token=delta * np.tanh(delta / 2),
    )


def divergence(roots, out):
    # The direct proposal is deterministic. Observing the reference history
    # identifies the block boundary, since every mismatch ends its block.
    prompts = defaultdict(dict)
    for root in roots:
        group = list(selected(root))
        assert {a for a, _, _ in group} == {"native", "shared", "direct"}
        assert len({c["teacher_sha256"] for _, c, _ in group}) == 1
        for typ, cfg, items in group:
            assert cfg["args"]["kl"]
            seed = cfg["args"]["seed"]
            for row, traces in items:
                pid = row["prompt_id"]
                bucket = prompts[pid]
                info = bucket.setdefault(
                    seed, dict(n=row["n"], dataset=row["dataset"], vals={})
                )
                assert info["n"] == row["n"] and info["dataset"] == row["dataset"]
                # Direct DFlash's prefill is BF16, hence term zero.
                assert sum(tr["n"] for tr in traces) + int(typ == "direct") == row["n"]
                arrays = defaultdict(lambda: np.zeros(3))
                # A one-token completion can end in the common BF16 prefill.
                # Keep it in the Monte Carlo denominator for all direct arms.
                if typ == "direct" and not traces:
                    assert row["n"] == 1
                    for slack in (0.0, 0.25, 0.5, 1.0, 2.0):
                        arrays["d" + str(slack)] = np.zeros(3)
                for tr in traces:
                    for key, values in tr["sums"].items():
                        arrays[key] += np.array(values)
                for key, arr in arrays.items():
                    if typ == "native" and key != "r":
                        continue
                    k = (
                        "native_4bit"
                        if typ == "native"
                        else ("shared_4bit" if key == "r" else key)
                    )
                    assert k not in info["vals"]
                    info["vals"][k] = arr
    names = sorted(next(iter(next(iter(prompts.values())).values()))["vals"])
    assert set(names) == {"shared_4bit", "native_4bit"} | {
        m + str(d) for m in "sd" for d in (0.0, 0.25, 0.5, 1.0, 2.0)
    }
    seeds = sorted(next(iter(prompts.values())))
    matrix = []
    length = []
    datasets = []
    raw = []
    for pid, obs in sorted(prompts.items()):
        assert sorted(obs) == seeds
        m = np.zeros((len(names), 3))
        n = 0
        for seed, v in obs.items():
            n += v["n"]
            assert sorted(v["vals"]) == names
            for j, k in enumerate(names):
                m[j] += v["vals"][k]
                raw.append(
                    dict(
                        prompt_id=pid,
                        dataset=v["dataset"],
                        seed=seed,
                        n=v["n"],
                        method=k,
                        forward_kl=v["vals"][k][0],
                        reverse_at_p=v["vals"][k][1],
                        tv=v["vals"][k][2],
                    )
                )
        length.append(n)
        matrix.append(m)
        datasets.append(v["dataset"])
    X = np.array(matrix)
    N = np.array(length)
    ds = np.array(datasets)
    assert X.shape == (len(prompts), len(names), 3)
    # One assertion per sampled history, not just per prompt or pooled result.
    per_law = defaultdict(list)
    for row in raw:
        if row["method"] not in {"shared_4bit", "native_4bit"}:
            per_law[row["method"]].append((row["tv"], row["forward_kl"], row["n"]))
    for name, data in per_law.items():
        retention_bounds(*np.asarray(data).T, delta=float(name[1:]))
    bounds = []
    summary = []
    compare = []
    contrasts = []
    hazards = []
    for dataset in ("all", *sorted(set(ds))):
        mask = np.ones(len(N), bool) if dataset == "all" else ds == dataset
        group = X[mask]
        tokens = N[mask]
        idx = sample_index(ds[mask])
        nseq = len(group) * len(seeds)
        # One rejection probability at each BF16 prefix after prompt prefill.
        # Every sampled target prefix contributes, irrespective of where a
        # particular replica draw would have been rejected during decoding.
        exact = group[:, names.index("shared_4bit"), 2]
        post = tokens - len(seeds)
        assert (post >= 0).all()
        for i, key in enumerate(names):
            v = group[:, i, :]
            per_token = ci_ratio(v[:, 0], tokens, idx)
            per_seq = ci_ratio(v[:, 0], np.full(len(v), len(seeds)), idx)
            if key in per_law:
                if key.startswith("s") and post.sum() and exact.sum() > 0:
                    q = exact - v[:, 2]
                    assert (q >= -1e-9 * tokens).all()
                    reject = ci_ratio(100 * q, post, idx)
                    avoided = ci_ratio(100 * v[:, 2], exact, idx)
                    hazards.append(
                        dict(
                            task=dataset,
                            method=key,
                            positions=int(post.sum()),
                            reject_pct=reject["estimate"],
                            reject_lo=reject["lo"],
                            reject_hi=reject["hi"],
                            relative_reduction_pct=avoided["estimate"],
                            reduction_lo=avoided["lo"],
                            reduction_hi=avoided["hi"],
                        )
                    )
                gain = ci_ratio(100 * v[:, 2], tokens, idx)
                bounds.append(
                    dict(
                        task=dataset,
                        method=key,
                        lo_pp=gain["lo"],
                        hi_pp=gain["hi"],
                        **retention_bounds(v[:, 2], v[:, 0], tokens, float(key[1:])),
                    )
                )
            summary.append(
                dict(
                    task=dataset,
                    method=key,
                    n=nseq,
                    positions=int(tokens.sum()),
                    forward_kl_per_token=per_token["estimate"],
                    lo=per_token["lo"],
                    hi=per_token["hi"],
                    forward_kl_per_sequence=per_seq["estimate"],
                    seq_lo=per_seq["lo"],
                    seq_hi=per_seq["hi"],
                    reverse_on_reference_prefixes=v[:, 1].sum() / tokens.sum(),
                    mean_tv=v[:, 2].sum() / tokens.sum(),
                )
            )
            if key.startswith("s"):
                refs = ["native_4bit"]
                if key != "shared_4bit":
                    refs.extend(["shared_4bit", "d" + key[1:]])
                # Reuse the greedy matched-gap operating points. We do not fit or
                # interpolate a tolerance on the sampled continuations.
                if key == "s1.0":
                    refs.append("d0.5")
                for baseline in refs:
                    other = group[:, names.index(baseline), 0]
                    contrasts.append(
                        dict(
                            task=dataset,
                            method=key,
                            reference=baseline,
                            **ci_ratio(
                                v[:, 0] - other, np.full(len(v), len(seeds)), idx
                            ),
                        )
                    )
                    if other.sum() <= 1e-8:
                        continue
                    compare.append(
                        dict(
                            task=dataset,
                            method=key,
                            reference=baseline,
                            **ci_ratio(v[:, 0], other, idx),
                        )
                    )
    outcsv(out, "kl", summary)
    outcsv(out, "paired_kl_ratio", compare)
    outcsv(out, "paired_kl_difference", contrasts)
    outcsv(out, "kl_prompts", raw)
    outcsv(out, "retention_bounds", bounds)
    if hazards:
        outcsv(out, "reference_rejection", hazards)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=("screen", "greedy", "kl"))
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.task == "kl":
        divergence(a.runs, a.out)
    elif a.task == "greedy":
        full_greedy(a.runs[0], a.out)
    else:
        screen(a.runs[0], a.out)
