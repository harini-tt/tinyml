"""Two-request, cold-cache arrival experiments on the native A6000 serving engines."""
import json
import numpy as np

from steve.utils import read_jsonl
from tools.engaging.backlog import ordered_tasks

GAPS = (0., .5, 1.5)


def paired_tasks():
    tasks = ordered_tasks(True)
    pairs = [tasks[i:i+2] for i in range(0, len(tasks), 2)]
    return [task for i, pair in enumerate(pairs) for task in (pair[::-1] if i % 2 else pair)]


def idle_gate(source):
    design = json.loads((source / "design.json").read_text())
    labels = ("w8-early-hier", f"w8-direct-{design['batch']}")
    runs = {}
    clean = []
    ids = design["ids"]
    for order in ("forward", "reverse"):
        for name in labels:
            rows = read_jsonl(source / (order + "-0.5") / name / "records.jsonl")
            if ids != [r["prompt_id"] for r in rows]:
                raise ValueError("Wrong prior arrival trace")
            end = -1.
            flags = []
            for row in rows:
                flags.append(end <= row["arrival_s"])
                end = max(end, row["return_s"])
            clean.append(flags)
            runs[order, name] = rows
    idle = np.all(clean, axis=0)
    ratios = {}
    for order in ("forward", "reverse"):
        totals = [sum(r["return_s"] - r["arrival_s"] for use,r in zip(idle,runs[order,m],strict=True) if use)
                  for m in labels]
        ratios[order] = totals[1]/totals[0] if totals[0]>0 else 0.
    return dict(ids=[q for use,q in zip(idle,ids,strict=True) if use],ratios=ratios,
                advance=bool(idle.sum()>=12 and min(ratios.values())>=1.05))


def analyze(rows, expected_pairs=32):
    groups = [rows[i:i+2] for i in range(0, len(rows), 2)]
    if len(groups) != expected_pairs or any(len(g)!=2 for g in groups):
        raise ValueError(f"Expected {expected_pairs} separate pairs")
    for i, (a,b) in enumerate(groups):
        if (a["pair"] != i or b["pair"] != i or a["arrival_s"] != 0 or b["arrival_s"] < 0 or
                min(a["cached_tokens"],b["cached_tokens"]) != 0 or any(r["cached_tokens"]>r["common_input"] for r in (a,b)) or
                a["request_ids"] == b["request_ids"]):
            raise ValueError("Different pair, arrival, cache state or identifier")
    if len({r["request_ids"][0] for r in rows})!=2*expected_pairs:
        raise ValueError("Repeated native request ID")
    latency = np.array([r["return_s"]-r["arrival_s"] for r in rows])
    if min(latency)<=0:
        raise ValueError("Invalid measured completion delay")
    return dict(average_response_s=float(latency.mean()),p50_s=float(np.median(latency)),
                p95_s=float(np.quantile(latency,.95)),second_mean_s=float(latency[1::2].mean()),
                pairs_with_overlapping_requests=sum(b["dispatch_s"]<a["return_s"] for a,b in groups),
                mean_second_dispatch_lateness_s=float(np.mean([b["dispatch_s"]-b["arrival_s"] for _,b in groups])))
