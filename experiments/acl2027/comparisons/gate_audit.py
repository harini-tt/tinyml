"""Audit measured decisions and compute fixed-history gate sensitivity, without generation."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean


def run(folder):
    def read_csv(name):
        with (folder / name).open() as f:
            return list(csv.DictReader(f))

    pilot = json.loads((folder / "reference-pilot-details.json").read_text())
    stats = json.loads((folder / "reference-pilot-summary.json").read_text())
    assert len(pilot) == stats["gates"] == 387
    assert sum((row["ref"] >= -0.5) == (row["worker"] >= -0.5) for row in pilot) == stats["equal"] == 387
    assert sum(row["match"] for row in pilot) == stats["matches"] == 5624
    decisions = [row for row in pilot if "ref_stages" in row]
    assert len(decisions) == stats["rounds"] == 380
    assert all(row["ref_stages"] == row["worker_stages"] for row in decisions)
    rows = read_csv("gates.csv")
    assert all((float(r["first_score"]) >= -0.5) == (int(r["stages"]) > 1) for r in rows)
    assert Counter(int(r["stages"]) for r in rows) == {
        int(r["stages"]): int(r["count"]) for r in read_csv("stages.csv")
    }
    checks = Counter(r["prompt"] for r in rows)
    extended = Counter(r["prompt"] for r in rows if int(r["stages"]) > 1)
    assert len(checks) == 464 and sum(checks.values()) == 16050 and sum(extended.values()) == 498
    for r in read_csv("loop_and_agreement.csv"):
        assert checks[r["prompt"]] == int(r["checks"])
        assert extended[r["prompt"]] == int(r["extended"])
    for task in [*sorted({r["task"] for r in rows}), "all"]:
        scores = [float(r["first_score"]) for r in rows if task in ("all", r["task"])]
        print(task, "rounds", len(scores), "first gate openings on observed histories")
        for gate in (-0.5, -1, -2, -4, -8):
            count = sum(score >= gate for score in scores)
            print(f"  {gate:5g} {count:5d} {count / len(scores):6.2%}")

    # Sensitivity to aggregating per prompt. These times include prompt processing.
    all_rows = read_csv("per_prompt.csv")
    for task in ("all", "graded", "gsm8k", "humaneval", "mbpp", "chat"):
        tpot = {}
        for method in ("dloop", "direct", "exact"):
            times = [float(r["seconds"]) / int(r["tokens"]) for r in all_rows
                     if r["method"] == method and (task == "all" or task == r["task"]
                     or (task == "graded" and r["task"] != "chat"))]
            tpot[method] = mean(times)
        print(task, "ratio of mean time/token, exact vs DLoop", tpot["dloop"] / tpot["exact"])


if __name__ == "__main__":
    run(Path("analysis/d"))
