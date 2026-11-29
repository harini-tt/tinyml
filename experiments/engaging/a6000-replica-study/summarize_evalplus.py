"""Export aggregate HumanEval+ results and pair the tuned exact and relaxed policies."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.engaging.team_quality import difference


def summarize(receipt):
    result = dict(receipt, results={})
    for label, evaluation in receipt["results"].items():
        public = {k: v for k, v in evaluation.items() if k != "cases"}
        pairs = {}
        for candidate, control in (
            ("hier-d0-k48", "direct-d0"),
            ("hier-d1", "direct-d1"),
        ):
            grades = []
            for name in (control, candidate):
                rows = evaluation["cases"][name]
                scores = {r["prompt_id"]: r["correct"] for r in rows}
                if (
                    len(scores) != len(rows)
                    or any(type(s) is not bool for s in scores.values())
                    or sum(scores.values()) != evaluation["per_method"][name]["joint"]
                ):
                    raise ValueError(f"Invalid joint scores for {name}")
                grades.append(scores)
            pairs[f"{candidate}_vs_{control}"] = difference(*grades)
        public["paired_quality_tuned"] = pairs
        result["results"][label] = public
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(summarize(json.loads(args.receipt.read_text())), indent=2) + "\n"
    )
