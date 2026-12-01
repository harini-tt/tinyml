"""Draw experiment 1 figures from the committed Standard-panel summary."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
SIZE = (6.75, 2.45)
HIERARCHY = "#D55E00"
REFERENCE = "0.55"
MODELS = ("Qwen3-4B", "Qwen3-8B", "Llama 3.1 8B", "Gemma 4 12B")
BENCHMARKS = {"gsm8k": "GSM8K", "humaneval": "HumanEval", "mbpp": "MBPP", "chat": "MT-Bench"}
SETUP = "NVIDIA L40S · batch size 1 · Standard panel (464 prompts per model)"
POLICIES = {
    "Exact": ("direct_stock_d0", "Exact hierarchy vs. stock exact DFlash"),
    "Relaxed": ("direct_d1", r"Relaxed hierarchy vs. tuned DFlash (both $\delta=1$)"),
}
GEMMA_PHASES = {
    "draft_forward": ("DFlash forward", "#56B4E9"),
    "middle_verify": ("4-bit middle verify", "#D55E00"),
    "bf16_verify": ("Final BF16 verify", "#0072B2"),
    "other_decode": ("Other decode", "#949494"),
}
STYLE = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "lines.markersize": 4, "pdf.fonttype": 42,
}


def speed_points(axis, positions, points, **style):
    values = [float(point["speedup"]) for point in points]
    errors = [
        [value - float(point["ci_low"]) for point, value in zip(points, values)],
        [float(point["ci_high"]) - value for point, value in zip(points, values)],
    ]
    axis.errorbar(
        positions, values, yerr=errors, color=HIERARCHY, linestyle="none",
        elinewidth=0.8, capsize=2, **style,
    )


def save(fig, out, name):
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    for path in paths:
        fig.savefig(path, dpi=300)
    plt.close(fig)
    return paths


def plot_overall(rows, out):
    fig, (speed, acceptance) = plt.subplots(1, 2, figsize=SIZE, layout="constrained")
    fig.suptitle(SETUP)
    for offset, (policy, (_, label)) in zip((-0.12, 0.12), POLICIES.items()):
        points = [rows[model, policy, "all"] for model in MODELS]
        positions = [i + offset for i in range(len(MODELS))]
        fill = HIERARCHY if policy == "Exact" else "white"
        marks = dict(marker="o", markerfacecolor=fill)
        speed_points(speed, positions, points, label=label, **marks)
        acceptance.plot(
            positions, [float(p["accepted_per_check"]) for p in points],
            color=HIERARCHY, linestyle="none", **marks,
        )
    speed.axhline(1, color=REFERENCE, linewidth=0.7, zorder=0)
    speed.set_ylabel(r"Completion-time speedup ($\times$)")
    acceptance.set_ylabel("Accepted draft tokens per BF16 check")
    acceptance.set_ylim(bottom=0)
    for axis in (speed, acceptance):
        axis.set_xticks(range(len(MODELS)), MODELS)
    handles, labels = speed.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False, ncol=2)
    return save(fig, out, "fig_l40s_four_model")


def plot_by_benchmark(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=SIZE, layout="constrained", sharey=True)
    fig.suptitle(SETUP)
    for axis, (policy, (_, label)) in zip(axes, POLICIES.items()):
        for offset, model, marker in zip((-0.27, -0.09, 0.09, 0.27), MODELS, ("o", "s", "^", "D")):
            points = [rows[model, policy, dataset] for dataset in BENCHMARKS]
            speed_points(
                axis, [i + offset for i in range(len(BENCHMARKS))], points,
                marker=marker, label=model,
            )
        axis.axhline(1, color=REFERENCE, linewidth=0.7, zorder=0)
        axis.set_xticks(range(len(BENCHMARKS)), BENCHMARKS.values())
        axis.set_xlabel(label)
    axes[0].set_ylabel(r"Completion-time speedup ($\times$)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    return save(fig, out, "fig_l40s_speedup_by_benchmark")


def plot_gemma(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=SIZE, layout="constrained", sharex=True)
    fig.suptitle("Gemma 4 12B · L40S · batch size 1 · 16 prompts per benchmark")
    for axis, dataset in zip(axes, ("gsm8k", "chat")):
        axis.set_title(BENCHMARKS[dataset])
        subset = [row for row in rows if row["dataset"] == dataset]
        for position, row in enumerate(subset):
            start = 0.0
            for phase, (label, color) in GEMMA_PHASES.items():
                width = float(row[phase])
                axis.barh(position, width, left=start, height=0.55, color=color, label=label if position == 0 else None)
                start += width
            axis.text(start + 0.2, position, f"{float(row['decode']):.2f}", va="center")
        axis.set_yticks(range(len(subset)), [row["method"] for row in subset])
        axis.invert_yaxis()
        axis.set_xlim(0, 22)
        axis.set_xlabel("Decode time (ms per generated token)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False, ncol=4)
    return save(fig, out, "fig_gemma_decode_phases")


def draw(data=HERE / "data", out=HERE):
    plt.rcParams.update(STYLE)
    rows = {}
    with (data / "l40s_four_model_data.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            policy = row["policy"]
            baseline, _ = POLICIES[policy]
            if row["baseline"] != baseline:
                raise ValueError(f"Unexpected {policy} baseline: {row['baseline']}")
            rows[row["model"], policy, row["dataset"]] = row
    out.mkdir(parents=True, exist_ok=True)
    with (data / "gemma_decode_phases.csv").open(newline="") as file:
        gemma_rows = list(csv.DictReader(file))
    return plot_overall(rows, out) + plot_by_benchmark(rows, out) + plot_gemma(gemma_rows, out)


def main():
    for path in draw():
        print(path)


if __name__ == "__main__":
    main()
