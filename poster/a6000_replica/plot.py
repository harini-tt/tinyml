"""Render the hardware replication figure from the adjacent summary table."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
WIDTH = 6.75
COLOR = "#D55E00"
STYLES = {
    0: dict(marker="o", markerfacecolor="white", linestyle="-", label="Ours, exact"),
    1: dict(marker="o", markerfacecolor=COLOR, linestyle="--", label=r"Ours, $\delta=1$"),
}
RC = {
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": .6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "xtick.direction": "out",
    "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": .6, "ytick.major.width": .6, "lines.linewidth": 1.2,
    "lines.markersize": 3.5, "errorbar.capsize": 1.5, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


def panel(ax, rows, *, categories, connect=False):
    positions = list(range(len(categories)))
    for delta, style in STYLES.items():
        series = {r["category"]: r for r in rows if int(r["delta"]) == delta}
        if set(series) != set(categories):
            raise ValueError(f"Incomplete panel for delta {delta}: {sorted(series)}")
        values = [float(series[c]["speedup"]) for c in categories]
        low = [val - float(series[c]["speedup_lo"]) for val, c in zip(values, categories)]
        high = [float(series[c]["speedup_hi"]) - val for val, c in zip(values, categories)]
        shift = 0 if connect else (-.11 if delta == 0 else .11)
        ax.errorbar([x + shift for x in positions], values, yerr=[low, high],
                    color=COLOR, elinewidth=.8, capthick=.8, markeredgewidth=.85,
                    **{**style, "linestyle": style["linestyle"] if connect else "none"})
    ax.set_xticks(positions, categories)
    ax.set_xlim(-.48, len(categories) - .52)
    ax.axhline(1, color=".6", linewidth=.6, zorder=0)
    ax.yaxis.set_major_locator(MultipleLocator(.25))


def draw(data=HERE/"data", out=HERE):
    with (data/"table_a6000_replica.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    present = {r["suite"] for r in rows}
    if present not in ({"standard"}, {"standard", "ood"}):
        raise ValueError("The figure requires complete Standard data and optionally complete OOD data")
    suites = [s for s in ("standard", "ood") if s in present]
    interim = len(suites) == 1
    plt.rcParams.update(RC)
    height = 2.38 if interim else 4.24
    fig, axes = plt.subplots(len(suites), 3, squeeze=False, sharey=True, figsize=(WIDTH, height),
                             gridspec_kw={"width_ratios": [1.66, 1.04, 1.1]})
    upper = max(float(r["speedup_hi"]) for r in rows)
    lower = min(float(r["speedup_lo"]) for r in rows)
    for i, suite in enumerate(suites):
        group = [r for r in rows if r["suite"] == suite]
        bench, hw, batch = axes[i]
        bench_rows = [r for r in group if r["view"] == "benchmark"]
        datasets = list(dict.fromkeys(r["category"] for r in bench_rows))
        panel(bench, bench_rows, categories=datasets)
        bench.tick_params(axis="x", labelrotation=26)
        for t in bench.get_xticklabels():
            t.set_ha("right")
            t.set_rotation_mode("anchor")
        panel(hw, [r for r in group if r["view"] == "hardware"], categories=["L40S", "RTX A6000"])
        panel(batch, [r for r in group if r["view"] == "batch"], categories=["1", "2", "4", "8"], connect=True)
        bench.set_ylabel(r"Completion speedup ($\times$)")
        if i == len(suites)-1:
            bench.set_xlabel("Benchmark")
            hw.set_xlabel("GPU")
            batch.set_xlabel("Batch size")
        for j, (ax, heading) in enumerate(zip(axes[i], ["Single request vs. stock DFlash", "Matched DFlash", "Batching vs. stock DFlash"])):
            letter = chr(ord("a") + i * 3 + j)
            ax.set_title(f"({letter})  {heading}", loc="left", fontsize=8, fontweight="normal", pad=5)
        bench.set_ylim(min(.75, lower-.045), max(2.03, upper+.05))
        if not interim:
            bench.text(0, 1.28, "Standard" if suite == "standard" else "Out-of-distribution",
                       transform=bench.transAxes, ha="left", fontsize=8)
    handles = [Line2D([], [], color=COLOR, markeredgewidth=.85, **s) for s in STYLES.values()]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.986, .996), ncol=2,
               handlelength=2.1, columnspacing=1.5)
    if interim:
        fig.text(.08, .957, "Interim · Standard only", fontsize=8, va="center")
    fig.subplots_adjust(left=.081, right=.987, bottom=.26 if interim else .15,
                        top=.76 if interim else .82, wspace=.24, hspace=.91)
    out.mkdir(exist_ok=True, parents=True)
    stem = "fig_a6000_replica_interim" if interim else "fig_a6000_replica"
    outputs = [out / f"{stem}.{ext}" for ext in ("pdf", "png")]
    fig.savefig(outputs[0], metadata={"CreationDate": None})
    fig.savefig(outputs[1], dpi=300)
    plt.close(fig)
    return outputs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE/"data")
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    draw(args.data, args.out)
