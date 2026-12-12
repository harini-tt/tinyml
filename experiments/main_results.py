"""Standard panel: four models on one L40S, batch size one."""

from experiments._tables import read, report


def measurements(data):
    """Keep the paper's two distinct DFlash controls explicit in every panel."""
    baselines = {"Exact": "direct_stock_d0", "Relaxed": "direct_d1"}
    for row in read(data, "l40s_four_model_data"):
        if row["baseline"] != baselines[row["policy"]]:
            raise ValueError(f"Unexpected {row['policy']} baseline: {row['baseline']}")
        yield row


def table(data):
    """Report pooled speedup and its paired interval against the recorded baseline."""
    for row in measurements(data):
        if row["dataset"] != "all":
            continue
        yield {
            "model": row["model"],
            "policy": row["policy"],
            "baseline": row["baseline"],
            "pairs": row["pairs"],
            "speedup": f"{float(row['speedup']):.4f}",
            "ci_low": f"{float(row['ci_low']):.4f}",
            "ci_high": f"{float(row['ci_high']):.4f}",
            "accepted_per_check": f"{float(row['accepted_per_check']):.2f}",
        }


if __name__ == "__main__":
    report(table)
