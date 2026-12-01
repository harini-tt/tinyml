"""Draw the four-format GSM8K ablation from the bundled poster table."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
PAGE_WIDTH, HEIGHT = 6.75, 1.95
DPI = 300
VERMILLION = "#D55E00"
RC = {
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "xtick.direction": "out",
    "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2,
    "lines.markersize": 3.5, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
}
PANELS = (
    ("throughput_tps", "Throughput\n(tokens/s)", (190, 330), [200, 250, 300]),
    ("speedup_matched_direct", "Completion speedup\nvs. matched DFlash ($\\times$)", (0.94, 1.64), [1, 1.25, 1.5]),
    ("inner_round_ms", "Middle-model round\nlatency (ms)", (12.8, 19.9), [14, 16, 18]),
    ("bf16_argmax_agreement_pct", "Agreement with BF16\nargmax (%)", (98, 100), [98, 99, 100]),
)
MARKER = {"Exact": {"face": VERMILLION, "offset": 0.14}, "Relaxed": {"face": "white", "offset": -0.14}}


def draw(data: Path, out: Path):
    with (Path(data) / "table_middle_precision.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    formats = list(dict.fromkeys(row["middle_format"] for row in rows))
    policies = list(dict.fromkeys(row["policy"] for row in rows))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(PANELS), sharey=True, figsize=(PAGE_WIDTH, HEIGHT))
        fig.subplots_adjust(left=0.08, right=0.98, bottom=0.24, top=0.75, wspace=0.30)
        for index, (ax, (metric, label, limits, ticks)) in enumerate(zip(axes, PANELS)):
            for row in rows:
                marker = MARKER[row["policy"]]
                y = len(formats) - 1 - formats.index(row["middle_format"]) + marker["offset"]
                x = float(row[metric])
                if metric == "speedup_matched_direct":
                    ax.errorbar(x, y, xerr=[[x - float(row["speedup_lo"])], [float(row["speedup_hi"]) - x]],
                                fmt="none", ecolor=VERMILLION, elinewidth=0.8, capsize=1.5, capthick=0.8)
                ax.plot(x, y, "o", color=VERMILLION, markerfacecolor=marker["face"], markeredgewidth=0.85)
            if metric == "speedup_matched_direct":
                ax.axvline(1, color="0.6", lw=0.6, zorder=0)
            ax.set(xlabel=label, xlim=limits, xticks=ticks, ylim=(-0.5, len(formats) - 0.5))
            ax.set_yticks(range(len(formats)), formats[::-1])
            ax.tick_params(axis="y", length=2.5 if index == 0 else 0)
            ax.text(0, 1.05, f"({chr(97 + index)})", transform=ax.transAxes, fontsize=8)
        handles = []
        for policy in policies:
            row = next(r for r in rows if r["policy"] == policy)
            detail = f"$K={row['buffer_tokens']}$" if policy == "Exact" else f"$\\delta={row['delta']},\\ K={row['buffer_tokens']}$"
            handles.append(Line2D([], [], marker="o", linestyle="none", color=VERMILLION,
                                  markerfacecolor=MARKER[policy]["face"], markeredgewidth=0.85,
                                  label=f"{policy} ({detail})"))
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.99),
                   ncol=len(handles), handlelength=1.0, handletextpad=0.4, columnspacing=1.6)
        paths = [out / "fig_middle_precision.pdf", out / "fig_middle_precision.png"]
        fig.savefig(paths[0], metadata={"CreationDate": None})
        fig.savefig(paths[1], dpi=DPI)
        plt.close(fig)
        return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    for path in draw(args.data, args.out):
        print(path)


if __name__ == "__main__":
    main()
