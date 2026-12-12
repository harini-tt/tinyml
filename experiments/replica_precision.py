"""Pooled middle-verifier precision comparison."""

from experiments._tables import read, report


def table(data):
    """Compare wall time with matched DFlash, separately from token throughput."""
    for row in read(data, "precision"):
        if row["dataset"] != "all":
            continue
        yield {
            "format": row["format"],
            "delta": row["delta"],
            "buffer": row["buffer"],
            "tokens_per_s": f"{float(row['tokens_per_s']):.2f}",
            "agreement_pct": f"{100 * float(row['bf16_argmax_agreement']):.2f}",
            "vs_direct": f"{float(row['wall_vs_matched']):.4f}",
            "ci_low": f"{float(row['wall_vs_matched_lo']):.4f}",
            "ci_high": f"{float(row['wall_vs_matched_hi']):.4f}",
        }


if __name__ == "__main__":
    report(table)
