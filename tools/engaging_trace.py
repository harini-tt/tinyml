"""Collect decision-level calibration data and test whether rejections cluster within a prompt."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run
from tools.engaging_bench import MAN, check_records, check_trace, configuration, identity


def transition_counts(events):
    a, b = events[:-1], events[1:]
    return np.array([np.sum(a & b), np.sum(a), np.sum(~a & b), np.sum(~a)], dtype=int)


def transition_difference(counts):
    rr, r, ar, a = counts
    return rr/r-ar/a if r and a else float("nan")


def analyze(rows, trace, *, resamples=2000):
    by_request = defaultdict(list)
    for c in trace:
        by_request[c["request"]].append(c)
    groups = [by_request[r["request_ids"][0]] for r in rows]
    visible = sum(r["completion_tokens"] for r in rows)
    bins = []
    for threshold in (.25,.5,1.):
        flagged = judged = recovered = coverable = rejected = 0
        for cycles in groups:
            for c in cycles:
                margins = c["margins"]
                if len(margins) != c["drafted"]:
                    raise ValueError("Expected replica margins at every drafted position")
                first = c["accepted"]
                mismatch = first < c["drafted"]
                flagged += sum(v < threshold for v in margins)
                judged += sum(v < threshold for v in margins[:first + int(mismatch)])
                rejected += mismatch
                if mismatch and margins[first] < threshold:
                    coverable += 1
                    recovered += c["second"]
        bins.append(dict(threshold=threshold, flagged_all_positions=flagged, flagged_on_verified_path=judged,
                         total_first_rejections=rejected, flagged_first_rejections=coverable,
                         flagged_runner_up_corrections=recovered, flags_per_visible_token=flagged/visible,
                         useful_share_of_prospective_flags=recovered/flagged if flagged else None))
    # Drop the terminal (often truncated) check. Preserve each request's rejection
    # count within eight-token width bands when shuffling for the conditional null.
    counts, strata, decisions = [], [], []
    for cycles in groups:
        seq = cycles[:-1]
        y = np.array([c["accepted"] < c["drafted"] for c in seq], dtype=bool)
        widths = np.array([(c["drafted"]-1)//8 for c in seq], dtype=int)
        counts.append(transition_counts(y))
        decisions.append(y)
        strata.append([np.flatnonzero(widths == w) for w in np.unique(widths)])
    counts = np.array(counts)
    total = counts.sum(axis=0)
    d = transition_difference(total)
    rng = np.random.default_rng(8182)
    boot, null = [], []
    for _ in range(resamples):
        boot.append(transition_difference(counts[rng.integers(0,len(groups),len(groups))].sum(axis=0)))
        shuffled_counts = np.zeros(4,dtype=int)
        for y, bands in zip(decisions,strata):
            perm = y.copy()
            for idx in bands:
                perm[idx] = rng.permutation(y[idx])
            shuffled_counts += transition_counts(perm)
        null.append(transition_difference(shuffled_counts))
    def interval(values):
        usable = [v for v in values if np.isfinite(v)]
        return np.quantile(usable,[.025,.5,.975]).tolist() if usable else None
    null = np.asarray(null)
    null = null[np.isfinite(null)]
    return dict(prompts=len(rows), visible_tokens=visible, trigger_bins=bins,
                transitions=dict(counts=total.tolist(),order=["reject_after_reject","after_reject","reject_after_full","after_full"],
                                 probability_difference=float(d) if np.isfinite(d) else None,
                                 prompt_bootstrap_025_50_975=interval(boot),
                                 shuffled_025_50_975=interval(null),
                                 one_sided_permutation_p=(int(sum(null>=d))+1)/(len(null)+1) if np.isfinite(d) and len(null) else None))


def collect(replica, out, gpu):
    study, trial = configuration("hier-exact","timing",replica,gpu,out)
    env = study["sglang"]["extra_env"]
    env.pop("TINYML_HIER_TIMING",None)
    env.update(TINYML_HIER_TRACE=str(out/"cycles.jsonl"),TINYML_HIER_MARGIN="0")
    rows = read_jsonl(MAN/"calibration.jsonl")
    n = run([trial],rows,study,"sglang",str(out/"method"))
    if n != {"ok":len(rows),"error":0,"unsupported":0}:
        raise ValueError(f"Incomplete development trace: {n}")
    records, trace = read_jsonl(out/"method/records.jsonl"), read_jsonl(out/"cycles.jsonl")
    check_records(records,[r["prompt_id"] for r in rows])
    proof = check_trace(records,trace,48)
    result = analyze(records,trace)
    write_json(out/"summary.json",dict(trace_proof=proof,**result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--replica",type=Path,required=True)
    parser.add_argument("--collect",action="store_true")
    args = parser.parse_args()
    out, replica = args.out.resolve(),args.replica.resolve()
    marker = json.loads((out/"gpu-smoke-passed.json").read_text())
    if marker["identity"] != identity(replica):
        raise ValueError("Trace collection requires this allocation's decoder smoke")
    dest = out/"calibration-trace"
    if args.collect:
        collect(replica,dest,marker["identity"]["gpu"])
        return
    dest.mkdir()
    with (dest/"method.log").open("x") as log:
        subprocess.run([sys.executable,"-m","tools.engaging_trace","--out",str(out),"--replica",str(replica),"--collect"],
                       check=True,stdout=log,stderr=subprocess.STDOUT)
    if "(mode=hier)" not in (dest/"method.log").read_text():
        raise ValueError("Expected hierarchy activation in method log")


if __name__=="__main__":
    main()
