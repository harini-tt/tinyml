"""Compare paired timings and report native verifier acceptance separately."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

COUNTS = {"gsm8k": 128, "humaneval": 128, "chat": 40}


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def by_prompt(rows: list[dict], counts: dict) -> dict:
    result = {row["prompt_id"]: row for row in rows}
    if (len(result) != len(rows) or Counter(row["dataset"] for row in rows) != counts
            or any(row["status"] != "ok" for row in rows)):
        raise ValueError("Expected complete successful results for the evaluation panel")
    return result


def summarize(timed: list[dict], traced: list[dict], events: list[dict],
              compare, check_trace, counts: dict | None = None) -> dict:
    counts = COUNTS if counts is None else counts
    direct = by_prompt([r for r in timed if r["trial"]["experiment"]["mode"] == "direct"], counts)
    hierarchy = by_prompt([r for r in timed if r["trial"]["experiment"]["mode"] == "head_to_replica"], counts)
    trace = by_prompt(traced, counts)
    if len(timed) != len(direct) + len(hierarchy) or direct.keys() != hierarchy.keys() or direct.keys() != trace.keys():
        raise ValueError("Timed and traced runs must cover the same prompt IDs")
    if any(
        event["delta"] != 0 for event in events
    ) or any(
        row["trial"]["experiment"]["mode"] != "head_to_replica" for row in traced
    ):
        raise ValueError("Expected traces from the exact hierarchy arm")

    for key, reference in direct.items():
        for row in (hierarchy[key], trace[key]):
            for field in ("manifest_sha256", "prompt_tokens", "generation_budget", "dataset"):
                if reference[field] != row[field]:
                    raise ValueError(f"Matched input differs for {key}: {field}")
        if hierarchy[key]["trial"] != trace[key]["trial"]:
            raise ValueError(f"Timed and traced hierarchy policy differ for {key}")
    check_trace(traced, events, width=48)

    events_by_request = defaultdict(list)
    for event in events:
        events_by_request[event["request"]].append(event)
    acceptance = {}
    for dataset in counts:
        ids = [i for i in direct if direct[i]["dataset"] == dataset]
        rounds = [event for i in ids for event in events_by_request[trace[i]["request_ids"][0]]]
        checks = sum(direct[i]["counters"]["bf16_verification_calls"] for i in ids)
        draft_accepted = sum(direct[i]["counters"]["bf16_verification_accepted"] for i in ids)
        proposed = sum(event["drafted"] for event in rounds)
        accepted = sum(event["accepted"] for event in rounds)
        acceptance[dataset] = {
            "dflash_accepted_candidates_per_bf16_check": draft_accepted / checks,
            "hierarchy_accepted_candidates_per_bf16_check": accepted / len(rounds),
            "hierarchy_accepted_fraction": accepted / proposed,
            "hierarchy_committed_tokens_per_bf16_check": sum(e["committed"] for e in rounds) / len(rounds),
            "traced_completions_matching_timed_hierarchy": sum(
                trace[i]["token_ids"] == hierarchy[i]["token_ids"] for i in ids
            ),
        }

    return {
        "timing": compare(list(direct.values()), list(hierarchy.values())),
        "acceptance": acceptance,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Pinned benchmark checkout")
    parser.add_argument("timed_records", type=Path)
    parser.add_argument("traced_records", type=Path)
    parser.add_argument("trace_events", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout.resolve()))
    from tools.engaging_bench import check_trace
    from tools.engaging_stats import comparison

    result = summarize(read_rows(args.timed_records), read_rows(args.traced_records),
                       read_rows(args.trace_events), comparison, check_trace)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
