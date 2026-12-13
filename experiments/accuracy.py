"""Compare task accuracy across the Standard and Untouched panels."""

from statistics import mean

from experiments._tables import by_arm, report


def table(data):
    """Calculate percentage-point changes from BF16 and the unweighted five-task mean."""
    changes = {}
    for panel, tasks in (("standard", ("gsm8k", "humaneval", "mbpp")), ("ood", ("svamp", "bigcodebench"))):
        rows = by_arm(data, f"table_{panel}_12arms")
        if "bf16" not in rows or (changes and rows.keys() != changes.keys()):
            raise ValueError(f"Expected BF16 and matching methods on both panels: {panel}")
        for arm, row in rows.items():
            scores = changes.setdefault(arm, {})
            for task in tasks:
                key = f"{task}_accuracy_pct"
                scores[f"{task}_pp"] = float(row[key]) - float(rows["bf16"][key])
    for arm, scores in changes.items():
        yield {"arm": arm, **{k: f"{v:.2f}" for k, v in scores.items()},
               "mean_pp": f"{mean(scores.values()):.3f}"}


if __name__ == "__main__":
    report(table)
