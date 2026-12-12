"""Compare fixed and early verification at different buffer caps."""

from experiments._tables import read, report


def table(data):
    """Report the throughput/acceptance tradeoff for each measured hierarchy policy."""
    rows = (r for r in read(data, "table_buffer_sweep") if r["kind"] == "hier")
    for row in sorted(rows, key=lambda r: (r["line"], int(r["buffer"]))):
        if row["trace_matches_timed"] != row["prompts"]:
            raise ValueError(f"Trace replay mismatch: {row['arm']}")
        yield {
            "policy": row["line"],
            "buffer": row["buffer"],
            "tokens_per_check": row["tokens_per_check"],
            "acceptance_pct": row["acceptance_pct"],
            "tok_per_s": row["tok_per_s"],
            "vs_direct": row["vs_direct"],
            "ci_low": row["vs_direct_lo"],
            "ci_high": row["vs_direct_hi"],
        }


if __name__ == "__main__":
    report(table)
