"""Reconstruct hierarchy round counts from validated request-matched worker traces."""

import argparse
from collections import defaultdict
from pathlib import Path

from steve.utils import read_jsonl, write_json
from tools.engaging_bench import check_trace, digest


def summarize(rows, traces, width):
    proof = check_trace(rows, traces, width)
    by_request = defaultdict(list)
    for cycle in traces:
        by_request[cycle["request"]].append(cycle)
    per_prompt = []
    for row in rows:
        cycles = by_request[row["request_ids"][0]]
        drafted = sum(c["drafted"] for c in cycles)
        accepted = sum(c["accepted"] for c in cycles)
        committed = sum(c["committed"] for c in cycles)
        # Each rejection commits exactly one correction beyond the surviving prefix.
        rejections = sum(c["accepted"] < c["drafted"] for c in cycles)
        if committed != accepted + rejections or committed + 1 != row["completion_tokens"]:
            raise ValueError("Worker decisions do not reconstruct the complete answer")
        per_prompt.append(
            dict(
                prompt_id=row["prompt_id"],
                dataset=row["dataset"],
                visible_tokens=row["completion_tokens"],
                inner_rounds=sum(c["rounds"] for c in cycles),
                outer_checks=len(cycles),
                proposed=drafted,
                accepted=accepted,
                committed=committed,
                rejections=rejections,
                runner_up_corrections=sum(c["second"] for c in cycles if c["accepted"] < c["drafted"]),
            )
        )
    metrics = {}
    for group in ["all", *sorted({r["dataset"] for r in rows})]:
        sel = [r for r in per_prompt if group == "all" or r["dataset"] == group]
        total = {k: sum(r[k] for r in sel) for k in sel[0] if k not in {"prompt_id", "dataset"}}

        def ratio(num, den):
            return total[num] / total[den] if total[den] else None

        metrics[group] = dict(
            prompts=len(sel),
            **total,
            bf16_acceptance=ratio("accepted", "proposed"),
            candidates_per_inner_round=ratio("proposed", "inner_rounds"),
            committed_per_check=ratio("committed", "outer_checks"),
            runner_up_share_of_rejections=ratio("runner_up_corrections", "rejections"),
        )
    return dict(proof=proof, metrics=metrics, per_prompt=per_prompt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, required=True)
    args = p.parse_args()
    out = summarize(read_jsonl(args.records), read_jsonl(args.trace), args.width)
    write_json(
        args.out, dict(records_sha256=digest(args.records), trace_sha256=digest(args.trace), **out)
    )


if __name__ == "__main__":
    main()
