"""Export aggregate HumanEval+ results and pair the tuned exact and relaxed policies."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.engaging.team_quality import difference


def summarize(receipt, result_label=None, timing=None):
    result = dict(receipt, results={})
    if result_label is not None:
        if result_label not in receipt["results"]:
            raise ValueError(f"Unknown grading panel {result_label}")
        if "unique_programs" in result:
            result["unique_programs_in_source_receipt"] = result.pop("unique_programs")
    for label, evaluation in receipt["results"].items():
        if result_label is not None and label != result_label:
            continue
        if timing is not None:
            expected = {name: {"timed": arm["records_sha256"], "graded": arm["graded_sha256"]}
                        for name, arm in timing["arms"].items()}
            if evaluation["input_sha256"] != expected:
                raise ValueError("Expanded grades refer to different native outputs or original grades")
            result.update(timing_job=timing["job"], gpu=timing["gpu"], model=timing["model"])
        public = {k: v for k, v in evaluation.items() if k != "cases"}
        pairs = {}
        if "hier-exact" in evaluation["cases"]:
            contrasts = [
                ("hier-exact", "dflash"), ("hier-relaxed", "dflash-relaxed"),
                ("hier-exact", "bf16"), ("hier-relaxed", "bf16"),
                ("replica-dflash", "bf16"), ("hier-relaxed", "replica-dflash"),
            ]
        else:
            contrasts = [("hier-d0-k48", "direct-d0"), ("hier-d1", "direct-d1")]
            contrasts.extend((name, "hier-d0") for name in ("hier-d025", "hier-d05", "hier-d1")
                             if name in evaluation["cases"] and "hier-d0" in evaluation["cases"])
        for candidate, control in contrasts:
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
        fixed = {key: value for key, value in pairs.items() if key.endswith("_vs_hier-d0")}
        public["paired_quality_tuned"] = {key: value for key, value in pairs.items() if key not in fixed}
        if fixed:
            public["paired_quality_fixed_buffer"] = fixed
        result["results"][label] = public
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--result-label")
    p.add_argument("--timing-summary", type=Path)
    args = p.parse_args()
    receipt = args.receipt.read_bytes()
    timing = json.loads(args.timing_summary.read_text()) if args.timing_summary else None
    result = summarize(json.loads(receipt), args.result_label, timing)
    if timing is not None:
        result["source_receipt_sha256"] = hashlib.sha256(receipt).hexdigest()
    args.output.write_text(json.dumps(result, indent=2) + "\n")
