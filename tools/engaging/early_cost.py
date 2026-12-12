"""Screen early-check signals on actual inner rounds, one decision per original outer verification."""

import argparse
from collections import defaultdict
from pathlib import Path

from steve.utils import read_jsonl, write_json
from tools.engaging_bench import check_trace


def screen(rows, trace, round_ms, verify_ms):
    check_trace(rows, trace, 48)
    request_groups = {r["request_ids"][0]: r["dataset"] for r in rows}
    # The controller chooses the first qualifying, nonterminal boundary of each observed cycle.
    grid = [("short", threshold, minimum, 0.0) for threshold in (1, 2, 3, 4) for minimum in (12, 16, 24)]
    grid += [
        ("risk", margin, minimum, cap)
        for margin in (0.25, 0.5, 1.0)
        for minimum in (8, 16, 24)
        for cap in (0.5, 1.0, 2.0)
    ]
    grid += [("margin", 0.5, 0, 0.0)]
    output = []
    for family, threshold, minimum, cap in grid:
        sums = defaultdict(
            lambda: dict(rounds=0, checks=0, avoided_rounds=0, extra_checks=0, early_corrections=0)
        )
        for c in trace:
            if c["request"] not in request_groups:
                continue
            n = c["rounds"]
            missed = saved = good = 0
            boundary = risk_milli = 0
            for i, length in enumerate(c["round_tokens"][:-1]):
                gaps = c["margins"][boundary : boundary + length]
                if len(gaps) != length:
                    raise ValueError("Missing causal margins")
                boundary += length
                risk_milli += round(1000 * sum(max(0.0, 1.0 - g / threshold) for g in gaps))
                trigger = (
                    length <= threshold
                    if family == "short"
                    else min(gaps) < threshold if family == "margin" else risk_milli >= round(1000 * cap)
                )
                if boundary >= minimum and trigger:
                    if c["accepted"] < boundary:
                        saved = n - i - 1
                        good = 1
                    else:
                        missed = 1
                    break
            for k in ("all", request_groups[c["request"]]):
                v = sums[k]
                v["rounds"] += n
                v["checks"] += 1
                v["avoided_rounds"] += saved
                v["extra_checks"] += missed
                v["early_corrections"] += good
        for v in sums.values():
            base = v["rounds"] * round_ms + v["checks"] * verify_ms
            v["modeled_phase_ratio"] = base / (
                base - v["avoided_rounds"] * round_ms + v["extra_checks"] * verify_ms
            )
        output.append(
            dict(family=family, threshold=threshold, min_tokens=minimum, cap=cap, groups=dict(sums))
        )
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", required=True, type=Path)
    p.add_argument("--trace", required=True, type=Path)
    p.add_argument("--round-ms", required=True, type=float)
    p.add_argument("--verify-ms", required=True, type=float)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if min(args.round_ms, args.verify_ms) <= 0:
        raise ValueError("Expected positive phase costs")
    rows = screen(read_jsonl(args.records), read_jsonl(args.trace), args.round_ms, args.verify_ms)
    write_json(
        args.out,
        dict(
            round_ms=args.round_ms,
            verify_ms=args.verify_ms,
            assumptions="One choice per observed check. Charge one additional full check on any false early trigger; "
            "save only remaining inner rounds on a correct early trigger. Later trajectory, prefill, and feature-extraction cost excluded.",
            grid=rows,
        ),
    )


if __name__ == "__main__":
    main()
