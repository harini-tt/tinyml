"""Identify why the BF16 verifier rejected exact proposals from each packed middle."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def rows(path):
    with path.open() as stream:
        yield from (json.loads(line) for line in stream)


def analyze(directory, prompt_ids, width):
    trace = directory / "cycles.jsonl"
    native = json.loads((directory / "acceptance.json").read_text())
    records = list(rows(directory / "method/records.jsonl"))
    if [r["prompt_id"] for r in records] != prompt_ids:
        raise ValueError("Trace records differ from the registered prompt panel")
    requests = {r["request_ids"][0] for r in records}
    if len(requests) != len(prompt_ids) or native["matching_timed_outputs"] != len(
        prompt_ids
    ):
        raise ValueError("Expected a unique traced request matching every timed output")
    reasons = Counter()
    checks = proposed = accepted = tied_accepted = tied_full = 0
    seen = set()
    for cycle in rows(trace):
        if cycle["request"] not in requests:
            continue
        seen.add(cycle["request"])
        matches, stops, gaps = (
            cycle[k] for k in ("argmax_matches", "stop_mismatches", "gaps")
        )
        n = cycle["drafted"]
        if (
            not (len(matches) == len(stops) == len(gaps) == n <= width)
            or n < 1
            or cycle["delta"] != 0
        ):
            raise ValueError("Expected exact verifier traces at the registered width")
        k = next((i for i, match in enumerate(matches) if not match), n)
        if cycle["accepted"] != k or cycle["committed"] != min(k + 1, n):
            raise ValueError("Exact replay differs from the native decision")
        if k < n:
            gap = gaps[k]
            if stops[k]:
                reason = "stop_token_mismatch"
            elif gap == 0:
                reason = "tied_maximum"
            elif 0 < gap <= 0.25:
                reason = "gap_0_to_0.25"
            elif 0.25 < gap <= 0.5:
                reason = "gap_0.25_to_0.5"
            elif 0.5 < gap <= 1:
                reason = "gap_0.5_to_1"
            elif gap > 1:
                reason = "gap_above_1"
            else:
                raise ValueError(f"Invalid verifier logit gap {gap}")
            reasons[reason] += 1
        tied = next(
            (i for i in range(k, n) if not matches[i] and (stops[i] or gaps[i] != 0)), n
        )
        tied_accepted += tied
        tied_full += int(tied == n)
        checks += 1
        proposed += n
        accepted += k
    metric = native["metrics"]["all"]
    if seen != requests or [checks, proposed, accepted] != [
        metric[k] for k in ("outer_checks", "proposed", "accepted")
    ]:
        raise ValueError(
            "Exact replay totals differ from the validated native analysis"
        )
    with trace.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "width": width,
        "requests": len(requests),
        "checks": checks,
        "proposed": proposed,
        "exact_accepted": accepted,
        "exact_full_matches": checks - sum(reasons.values()),
        "first_rejection_counts": dict(sorted(reasons.items())),
        "tied_maximum_accepted": tied_accepted,
        "tied_maximum_full_matches": tied_full,
        "trace_sha256": digest,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("allocation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    design = json.loads((args.allocation / "design.json").read_text())
    if design["suite"] != "middle" or len(design["prompt_ids"]) != 128:
        raise ValueError("Expected the complete packed middle-precision GSM8K panel")
    arms = {
        a["precision"]: analyze(
            args.allocation / "trace" / a["name"], design["prompt_ids"], a["width"]
        )
        for a in design["arms"]
        if a["method"] == "hier-exact"
    }
    if set(arms) != {"int4", "nvfp4", "int8"}:
        raise ValueError("Missing packed middle precision")
    result = {
        "job": args.allocation.parent.name,
        "gpu": design["gpu"],
        "model": design["model"],
        "source_panel_sha256": design["panel_sha"],
        "arms": arms,
        "interpretation": "The alternative replay accepts a different token only when it ties the verifier maximum and neither token is a stop. Each buffer keeps its original history and proposals.",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
