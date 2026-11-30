"""Plot paired completion speed and acceptance length for Llama batch scaling."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
BATCHES = (1, 2, 4, 8)


def main():
    report = json.loads((ROOT / "llama-l40s-batch-v1-summary.json").read_text())
    runs = {(r["batch_size"], r["policy"]): r for r in report["comparisons"]}
    if report["panel_prompts"] != 256 or len(runs) != 8 or any(
        run["peak_lanes"] != batch or run["trace_vs_timed"]["exact_match"] != 256
        for (batch, _), run in runs.items()
    ):
        raise ValueError("Incomplete batch sweep or verifier trace")

    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
        "lines.markersize": 3.5, "pdf.fonttype": 42,
    })
    fig, (speed, accepted) = plt.subplots(1, 2, figsize=(6.75, 2.25), layout="constrained")
    for policy, style in (("exact", "-"), ("relaxed", "--")):
        records = [runs[b, policy] for b in BATCHES]
        points = [r["speedup"]["all"] for r in records]
        values = [p["wall_speedup"] for p in points]
        orange = {"color": "#D55E00", "marker": "o", "linestyle": style}
        speed.errorbar(BATCHES, values, yerr=[
            [v - p["wall_ci95"][0] for v, p in zip(values, points, strict=True)],
            [p["wall_ci95"][1] - v for v, p in zip(values, points, strict=True)],
        ], capsize=2, **orange)
        accepted.plot(
            BATCHES, [r["hierarchy_accepted_per_check"]["all"] for r in records],
            label=f"Hierarchy, {policy}", **orange,
        )
        accepted.plot(
            BATCHES, [r["reference_accepted_per_check"]["all"] for r in records],
            color="#0072B2", marker="s", linestyle=style, label=f"DFlash, {policy}",
        )

    speed.set_ylabel(r"Speedup over matched DFlash ($\times$)")
    speed.axhline(1, color="0.55", linewidth=0.7, zorder=0)
    accepted.set_ylabel("Accepted tokens per BF16 check")
    accepted.set_ylim(0, 17)
    for axis in (speed, accepted):
        axis.set_xscale("log", base=2)
        axis.set_xticks(BATCHES, [str(b) for b in BATCHES])
        axis.set_xlabel("Batch size")
    handles, labels = accepted.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside upper center", ncol=4, frameon=False,
        fontsize=7, handlelength=4,
    )
    fig.savefig(ROOT / "plots/fig_llama_batch_scaling.pdf")
    fig.savefig(ROOT / "plots/fig_llama_batch_scaling.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
