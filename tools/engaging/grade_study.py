"""Grade the actual outputs of variable-method studies and reproduce their timing comparisons."""
import argparse
import json
from pathlib import Path
from tools.engaging_grade import publish_grades
from tools.engaging_stats import comparison


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=("native-qs", "delta-curve", "draft-w8", "policy-factorial"))
    p.add_argument("runs", type=Path)
    p.add_argument("image", type=Path)
    args = p.parse_args()
    complete = list(args.runs.glob(f"{args.study}-*/paired.json"))
    if args.study == "draft-w8" and not complete:
        decisions = list(args.runs.glob("draft-w8-*/development.json"))
        if len(decisions) == 1 and not json.loads(decisions[0].read_text())["promoted"]:
            print("No held-out study promoted.")
            return
    if len(complete) != 1:
        raise ValueError(f"Expected one completed {args.study} attempt")
    run = complete[0].parent
    timed = json.loads(complete[0].read_text())
    if args.study == "native-qs":
        timed = timed["results"]
    pairs = [key.split("_vs_") for key in timed]
    phase = "confirmation" if args.study in ("draft-w8","policy-factorial") else "evaluation"
    names = sorted({m for pair in pairs for m in pair})
    paths = {name: run / phase / name / "method/records.jsonl" for name in names}
    def analyze(rows):
        results = {}
        for a, b in pairs:
            key = f"{a}_vs_{b}"
            r = comparison(rows[b], rows[a])
            for dataset, old in timed[key].items():
                if any(r[dataset][k] != v for k,v in old.items() if k not in
                       ("wins","losses","accuracy_difference","quality_lower_95","clears_one_point_budget")):
                    raise ValueError("Grading changed a timed measurement")
            results[key] = r
        return results

    publish_grades(args.image.resolve(strict=True), run, phase, paths, analyze)


if __name__ == "__main__":
    main()
