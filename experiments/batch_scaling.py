"""Standard batch panel: concurrency, throughput and matched speedup."""

from experiments._tables import by_arm, report


def table(data):
    """Join the fixed-round measurements to their matched-DFlash confidence intervals."""
    batch = by_arm(data, "table_bsz_standard")
    intervals = by_arm(data, "batch_intervals")
    if intervals.keys() != {arm for arm, row in batch.items() if row["speedup_vs_matched_direct"]}:
        raise ValueError("Batch confidence intervals must cover exactly the matched comparisons")
    for arm, interval in intervals.items():
        row = batch[arm]
        yield {
            "arm": row["arm"],
            "batch_size": row["batch_size"],
            "tok_per_s": row["tok_per_s"],
            "mean_active_lanes": row["mean_active_lanes"],
            "vs_direct": row["speedup_vs_matched_direct"],
            "ci_low": interval["speedup_lo"],
            "ci_high": interval["speedup_hi"],
        }


if __name__ == "__main__":
    report(table)
