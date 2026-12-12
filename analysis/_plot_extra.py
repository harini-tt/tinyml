"""Additional CSV-backed charts; run in the generator's isolated Matplotlib process."""

import sys
from pathlib import Path

from experiments import main_results
from experiments._tables import DATA, read
from poster.exp1_four_models import plot
import matplotlib.pyplot as plt


def multibench(data, output):
    # The 12-arm CSVs carry per-task speedups but only *pooled* intervals and τ.
    # Never substitute the four-model run's acceptance lengths for those values.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, layout="constrained")
    fig.suptitle("Qwen3-8B on L40S, batch size 1")
    panels = (
        ("standard", "Standard", plot.BENCHMARKS),
        ("ood", "Untouched", {"svamp": "SVAMP", "bigcodebench": "BigCodeBench",
                              "chat": "Chat", "translation": "Translation"}),
    )
    methods = (
        ("direct_d0", "Tuned DFlash, exact", "#56B4E9"),
        ("direct_d1", "Tuned DFlash, δ = 1", "#0072B2"),
        ("hier_d0", "Hierarchy, exact", "#E79C6D"),
        ("hier_d1", "Hierarchy, δ = 1", plot.HIERARCHY),
    )
    for ax, (panel, title, tasks) in zip(axes, panels):
        rows = {r["arm"]: r for r in read(data, f"table_{panel}_12arms")}
        for i, (arm, label, color) in enumerate(methods):
            x = [j + (i - 1.5) * .2 for j in range(len(tasks))]
            y = [float(rows[arm][f"{task}_speedup_vs_bf16"]) for task in tasks]
            ax.bar(x, y, width=.18, color=color, label=label)
        ax.set_title(title)
        ax.set_xticks(range(len(tasks)), tasks.values())
        ax.grid(axis="y", linewidth=.4, color="#D9D2D4")
        ax.set_axisbelow(True)
        ax.axhline(1, color=plot.REFERENCE, linewidth=.8, linestyle="--")
    axes[0].set_ylabel("Completion-time speedup vs. greedy BF16 (×)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               frameon=False, ncol=4)
    fig.savefig(output / "readable-multibench.pdf")
    plt.close(fig)


def generate(data, output):
    plt.rcParams.update(plot.STYLE)
    multibench(data, output)
    if data == DATA or (data / "l40s_four_model_data.csv").is_file():
        rows = {(r["model"], r["policy"], r["dataset"]): r
                for r in main_results.measurements(data)}
        plot.plot_overall(rows, output)
        plot.plot_by_benchmark(rows, output)
    # The profile is bundled with the four-model study, not the final poster.
    # Custom inputs must supply their own profile to avoid mixing experiments.
    if data == DATA or (data / "gemma_decode_phases.csv").is_file():
        profile = plot.HERE / "data" if data == DATA else data
        plot.plot_gemma(read(profile, "gemma_decode_phases"), output)


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
