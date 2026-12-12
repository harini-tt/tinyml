"""Compare task accuracy across the Standard and Untouched panels."""

from statistics import mean

from experiments._tables import read, report


def table(data):
    """Calculate percentage-point changes from BF16 and the unweighted five-task mean."""
    changes = {}
    for panel in ("standard", "ood"):
        rows = read(data, f"table_{panel}_12arms")
        reference = next(row for row in rows if row["arm"] == "bf16")
        for row in rows:
            scores = changes.setdefault(row["arm"], {})
            for key in row:
                if key.endswith("_accuracy_pct"):
                    scores[key.removesuffix("_accuracy_pct") + "_pp"] = (
                        float(row[key]) - float(reference[key])
                    )
    for arm, scores in changes.items():
        if len(scores) != 5:
            raise ValueError(f"Incomplete task comparison for {arm}")
        yield {"arm": arm, **{k: f"{v:.2f}" for k, v in scores.items()},
               "mean_pp": f"{mean(scores.values()):.3f}"}


if __name__ == "__main__":
    report(table)
