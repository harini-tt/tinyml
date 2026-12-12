"""Verification slack at fixed buffer size, paired within each GPU run."""

from experiments._tables import read, report


def table(data):
    """Pair the two acceptance rates at each slack with the measured wall-time ratio."""
    rows = read(data, "table_delta_sweep")
    direct = {(r["run"], r["delta"]): r for r in rows if r["kind"] == "direct"}
    for row in sorted(rows, key=lambda r: float(r["delta"])):
        if row["kind"] != "hier":
            continue
        matched = direct[row["run"], row["delta"]]
        yield {
            "delta": row["delta"],
            "buffer": row["buffer"],
            "direct_acceptance_pct": matched["acceptance_pct"],
            "hier_acceptance_pct": row["acceptance_pct"],
            "direct_length_vs_bf16": matched["length_vs_bf16"],
            "hier_length_vs_bf16": row["length_vs_bf16"],
            "vs_direct": row["vs_direct"],
            "ci_low": row["vs_direct_lo"],
            "ci_high": row["vs_direct_hi"],
        }


if __name__ == "__main__":
    report(table)
