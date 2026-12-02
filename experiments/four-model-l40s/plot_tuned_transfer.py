"""Plot the four-model, batch-size-1 L40S comparison from saved Modal reports."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "plots"
MANIFEST = "e68e4977b32fbbe382eb0dca34c999e6138664a22a7f5b94fcb3b90b6d3b27ed"
MODELS = {
    "qwen3-4b": "Qwen3-4B",
    "qwen3-8b-main": "Qwen3-8B",
    "llama31-8b": "Llama 3.1 8B",
    "gemma4-12b": "Gemma 4 12B",
}
BENCHMARKS = {"gsm8k": "GSM8K", "humaneval": "HumanEval", "mbpp": "MBPP", "chat": "MT-Bench"}
COUNTS = dict(all=464, gsm8k=128, humaneval=128, mbpp=128, chat=80)
COMPARISONS = {
    "Exact": ("hier_d0", "direct_stock_d0"),
    "Relaxed": ("hier_d1", "direct_d1"),
}
HIERARCHY = "#D55E00"


def read_results():
    rows = {}
    for key, model in MODELS.items():
        path = ROOT / f"fourmodel-tuned-v1-{key}-summary.json"
        report = json.loads(path.read_text())
        if report["manifest_sha256"] != MANIFEST or report["prompts"] != COUNTS["all"]:
            raise ValueError(f"Unexpected Standard panel in {path.name}")
        for policy, (candidate, reference) in COMPARISONS.items():
            trace_check = report["trace_vs_timed"][candidate]
            if trace_check["total"] != trace_check["exact_match"] or trace_check["total"] != COUNTS["all"]:
                raise ValueError(f"Timed outputs and {policy} traces differ in {path.name}")
            for dataset, count in COUNTS.items():
                paired = report["paired"][f"{candidate}_vs_{reference}"][dataset]
                if paired["pairs"] != count:
                    raise ValueError(f"Unexpected {dataset} count in {path.name}")
                speed = paired["completion_time_speedup"]
                low, high = speed["paired_95pct"]
                rows[model, policy, dataset] = {
                    "source": path.name,
                    "baseline": reference,
                    "pairs": count,
                    "speedup": speed["estimate"],
                    "ci_low": low,
                    "ci_high": high,
                    "accepted_per_check": report["traces"][candidate][dataset]["accepted_per_check"],
                }
    return rows


def speed_points(axis, positions, points, **style):
    values = [point["speedup"] for point in points]
    axis.errorbar(
        positions, values,
        yerr=[[p["speedup"] - p["ci_low"] for p in points],
              [p["ci_high"] - p["speedup"] for p in points]],
        elinewidth=0.8, capsize=2, **style,
    )


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.pdf")
    fig.savefig(OUTPUT / f"{name}.png", dpi=300)
    plt.close(fig)


def overall_plot(rows):
    fig, (speed, acceptance) = plt.subplots(1, 2, figsize=(6.75, 2.25), layout="constrained")
    models = list(MODELS.values())
    for offset, policy in ((-0.12, "Exact"), (0.12, "Relaxed")):
        points = [rows[model, policy, "all"] for model in models]
        x = [i + offset for i in range(len(models))]
        fill = HIERARCHY if policy == "Exact" else "white"
        style = dict(color=HIERARCHY, marker="o", markerfacecolor=fill, linestyle="none")
        baseline = "stock DFlash" if policy == "Exact" else "relaxed DFlash"
        speed_points(speed, x, points, label=f"{policy} vs. {baseline}", **style)
        acceptance.plot(x, [p["accepted_per_check"] for p in points], **style)
    speed.axhline(1, color="0.55", linewidth=0.7, zorder=0)
    speed.set_ylabel(r"Completion-time speedup ($\times$)")
    acceptance.set_ylabel("Accepted tokens per BF16 check")
    acceptance.set_ylim(0, 53)
    labels = ["Qwen3-4B", "Qwen3-8B", "Llama 3.1\n8B", "Gemma 4\n12B"]
    for axis in (speed, acceptance):
        axis.set_xticks(range(len(models)), labels)
    handles, labels = speed.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", frameon=False, ncol=2)
    save(fig, "fig_l40s_four_model")


def benchmark_plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.25), layout="constrained", sharey=True)
    labels = list(BENCHMARKS.values())
    for axis, policy in zip(axes, COMPARISONS, strict=True):
        for offset, model, marker in zip((-0.27, -0.09, 0.09, 0.27), MODELS.values(), ("o", "s", "^", "D"), strict=True):
            points = [rows[model, policy, dataset] for dataset in BENCHMARKS]
            speed_points(
                axis, [i + offset for i in range(len(labels))], points,
                color=HIERARCHY, marker=marker, linestyle="none", label=model,
            )
        axis.axhline(1, color="0.55", linewidth=0.7, zorder=0)
        axis.set_xticks(range(len(labels)), labels)
        baseline = "stock DFlash" if policy == "Exact" else "relaxed DFlash"
        axis.set_xlabel(f"{policy} hierarchy vs. {baseline}")
    axes[0].set_ylabel(r"Completion-time speedup ($\times$)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    save(fig, "fig_l40s_speedup_by_benchmark")


def main():
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
        "lines.markersize": 3.8, "pdf.fonttype": 42,
    })
    rows = read_results()
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "l40s_four_model_data.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["model", "policy", "dataset", *next(iter(rows.values()))],
            lineterminator="\n",
        )
        writer.writeheader()
        for (model, policy, dataset), row in rows.items():
            writer.writerow(dict(model=model, policy=policy, dataset=dataset, **row))
    overall_plot(rows)
    benchmark_plot(rows)


if __name__ == "__main__":
    main()
