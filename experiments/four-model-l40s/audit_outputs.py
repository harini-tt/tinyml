"""Summarize paired pilot output agreement and the runner's GSM8K scores."""

import argparse
import json
from pathlib import Path


def audit(records: Path) -> dict:
    pairs = {}
    for line in records.read_text().splitlines():
        row = json.loads(line)
        mode = row["trial"]["experiment"]["mode"]
        key = (row["dataset"], row["prompt_id"], row["repetition"])
        pair = pairs.setdefault(key, {})
        if row["status"] != "ok" or mode in pair:
            raise ValueError(f"Invalid paired row: {key}")
        pair[mode] = row

    report = {}
    for dataset in ("gsm8k", "humaneval", "chat"):
        direct, hierarchy = zip(*[
            (pair["direct"], pair["head_to_replica"])
            for key, pair in pairs.items()
            if key[0] == dataset
        ], strict=True)
        if len(direct) != 8:
            raise ValueError(f"Expected eight pairs for {dataset}")
        paired = list(zip(direct, hierarchy, strict=True))
        if any(left["generation_budget"] != right["generation_budget"] for left, right in paired):
            raise ValueError(f"Generation budget mismatch for {dataset}")
        matches = [left["token_ids"] == right["token_ids"] for left, right in paired]
        uncapped = [match for match, (left, right) in zip(matches, paired, strict=True)
                    if not left["cap_hit"] and not right["cap_hit"]]
        report[dataset] = {
            "exact_output_matches": sum(matches),
            "pairs_with_neither_output_capped": len(uncapped),
            "exact_matches_with_neither_output_capped": sum(uncapped),
        }
        if dataset == "gsm8k":
            if any(type(row["correct"]) is not bool for row in direct + hierarchy):
                raise ValueError("A GSM8K result is missing its exact-answer score")
            report[dataset]["gsm8k_answer_scores"] = {
                "dflash_correct": sum(row["correct"] for row in direct),
                "hierarchy_correct": sum(row["correct"] for row in hierarchy),
                "both_correct": sum(left["correct"] and right["correct"] for left, right in paired),
            }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.records), indent=2))


if __name__ == "__main__":
    main()
