"""Standard batch panel: concurrency, throughput and matched speedup."""

from experiments._tables import read, report


def table(data):
    """Join the fixed-round measurements to their matched-DFlash confidence intervals."""
    batch = {r["arm"]: r for r in read(data, "table_bsz_standard")}
    for interval in read(data, "batch_intervals"):
        row = batch[interval["arm"]]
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
