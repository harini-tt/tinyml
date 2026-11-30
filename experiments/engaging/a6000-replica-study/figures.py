"""Render publication figures from the aggregate JSON produced by analyze_run and analyze_batches."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "RTX A6000": "#12676b",
    "L40S": "#a44e20",
    "exact": "#185c7e",
    "relaxed": "#a94b33",
}
DELTAS = (0, 0.25, 0.5, 1)
CODES = ("0", "025", "05", "1")


def errorbar(ax, x, results, **kwargs):
    y = np.asarray([r["estimate"] for r in results])
    low, high = np.asarray([r["paired_95pct"] for r in results]).T
    ax.errorbar(x, y, yerr=np.vstack((y - low, high - y)), capsize=3, lw=1.6, **kwargs)


def save(fig, destination):
    fig.savefig(destination, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def paper_batch_speeds(doc, out):
    sizes = [1, 2, 4, 8]
    positions = np.arange(len(sizes))
    figure, ax = plt.subplots(figsize=(7.2, 3.9))
    series = (
        ("r3_hier_w8_int4_d0", "Exact · 3 rounds", COLORS["exact"], "o", -0.06),
        ("r4_hier_w8_int4_d05", "Gap 0.5 · 4 rounds", "#58734a", "s", 0),
        ("r4_hier_w8_int4_d1", "Gap 1 · 4 rounds", COLORS["relaxed"], "D", 0.06),
    )
    for arm, label, color, marker, offset in series:
        bars = []
        for size in sizes:
            pair = doc["arms"][f"{arm}_b{size}"]["vs_stock_dflash"]["all"]
            bars.append({"estimate": pair["wall_speedup"], "paired_95pct": pair["wall_ci95"]})
        errorbar(ax, positions + offset, bars, color=color, marker=marker, label=label)
    ax.axhline(1, color="#555555", linewidth=1, linestyle="--")
    ax.set_xticks(positions, sizes)
    ax.set_xlabel("Concurrent requests per batch")
    ax.set_ylabel("Completion speed vs stock DFlash (×)")
    ax.set_title("Fixed-round hierarchy on RTX A6000 · 256 Standard prompts")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    figure.tight_layout()
    save(figure, out / "a6000-paper-batch.png")


def matched_frontier(documents, out, suite):
    documents = [r for r in documents if r["suite"] == suite]
    if not documents:
        return
    models = sorted({r["model"] for r in documents}, reverse=True)
    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(4.3 * len(models) + 0.35, 3.5),
        sharey=True,
        squeeze=False,
    )
    for ax, model in zip(axes.flat, models, strict=True):
        panel = [r for r in documents if r["model"] == model]
        measured_cards = {r["gpu"] for r in panel if not r["historical"]}
        panel = [
            r for r in panel if not r["historical"] or r["gpu"] not in measured_cards
        ]
        if (
            len(
                {
                    (
                        r["ordered_ids_sha256"],
                        r["production_checkpoint_sha256"],
                        tuple(sorted(r["model_revisions"].items())),
                    )
                    for r in panel
                }
            )
            != 1
        ):
            raise ValueError("Cross-GPU rows used different inputs or checkpoints")
        for r in panel:
            card = r["gpu"].removeprefix("NVIDIA ")
            offset = -0.012 if card == "RTX A6000" else 0.012
            tags = (
                ["d" + code for code in CODES]
                if suite == "frontier"
                else [str(d) for d in DELTAS]
            )
            estimates = []
            for tag in tags:
                pair = r["paired"].get(f"hier-{tag}_vs_direct-{tag}")
                estimates.append(
                    pair["all"]["completion_time_speedup"]
                    if pair
                    else {"estimate": np.nan, "paired_95pct": [np.nan, np.nan]}
                )
            errorbar(
                ax,
                np.array(DELTAS) + offset,
                estimates,
                marker="o",
                label=card + (" (historical)" if r["historical"] else ""),
                color=COLORS[card],
            )
        ax.axhline(1, color="#59636b", ls="--", lw=0.85)
        ax.set_xticks(DELTAS)
        ax.set_xlabel("Allowed BF16 logit gap")
        ax.set_title(
            model.replace("qwen3_", "Qwen3-").upper().replace("QWEN", "Qwen"),
            loc="left",
        )
        ax.legend(frameon=False, fontsize=9)
    axes[0, 0].set_ylabel("Completion speedup vs matched DFlash (×)")
    workload = "Math and code" if suite == "frontier" else "Single-turn chat"
    fig.suptitle(
        f"{workload} at a fixed 64-token buffer", x=0.08, ha="left", fontsize=13
    )
    fig.tight_layout()
    save(
        fig,
        out
        / ("hardware-thresholds.png" if suite == "frontier" else "chat-thresholds.png"),
    )


def middle(docs, out, suite="middle"):
    primary = next((r for r in docs if r["suite"] == suite), None)
    dense = next((r for r in docs if r["suite"] == "dense"), None)
    if not primary:
        return
    entries = [
        ("INT4", primary, "int4"),
        ("NVFP4", primary, "nvfp4"),
        ("INT8", primary, "int8"),
    ]
    if suite == "middle-fp8":
        entries.append(("FP8", primary, "fp8"))
    if dense:
        entries.extend([("NVFP4*", dense, "nvfp4"), ("BF16*", dense, "bf16")])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for delta, style, off in [(0, "exact", -0.10), (1, "relaxed", 0.10)]:
        x = np.arange(len(entries)) + off
        estimates = [
            doc["paired"][f"{key}-{delta}_vs_direct-0"]["gsm8k"][
                "completion_time_speedup"
            ]
            for _, doc, key in entries
        ]
        errorbar(
            axes[0], x, estimates, fmt="o", label=style.title(), color=COLORS[style]
        )
        traces = [
            (
                i,
                doc["arms"][f"{key}-{delta}"]
                .get("trace", {})
                .get("metrics", {})
                .get("gsm8k"),
            )
            for i, (_, doc, key) in enumerate(entries)
        ]
        points = [
            (
                i,
                dict(
                    estimate=t["accepted_per_check"],
                    paired_95pct=t["accepted_per_check_95"],
                ),
            )
            for i, t in traces
            if t
        ]
        if points:
            errorbar(
                axes[1],
                [x[i] for i, _ in points],
                [t for _, t in points],
                fmt="o",
                color=COLORS[style],
                label=style.title(),
            )
    for ax in axes:
        ax.set_xticks(
            np.arange(len(entries)), [entry[0] for entry in entries], rotation=15
        )
        ax.set_xlabel("Middle-model weight format")
    axes[0].axhline(1, color="#59636b", ls="--", lw=0.85)
    axes[0].set_ylabel("Completion speedup vs stock BF16 DFlash (×)")
    axes[1].set_ylabel("Accepted replica tokens per BF16 check")
    axes[0].legend(frameon=False)
    if not axes[1].lines:
        axes[1].text(
            0.5,
            0.5,
            "Awaiting traced replays",
            ha="center",
            va="center",
            transform=axes[1].transAxes,
        )
    card = primary["gpu"].removeprefix("NVIDIA ")
    fig.suptitle(f"Qwen3-8B on {card} · 128 GSM8K problems", fontsize=13)
    fig.tight_layout(rect=(0, 0.085, 1, 0.97))
    fig.text(
        0.08,
        0.018,
        "* Separate allocation with its own direct baseline and repeated NVFP4 anchor."
        if dense
        else "Both policies use a BF16 DFlash drafter and final verifier.",
        fontsize=9,
    )
    suffix = "-fp8" if suite == "middle-fp8" else ""
    save(fig, out / ("middle-precision-" + card.lower().replace(" ", "-") + suffix + ".png"))


def middle_factorial(doc, out):
    widths = (48, 64)
    x = np.arange(len(widths))
    fig, (speed, change) = plt.subplots(1, 2, figsize=(8.5, 3.6))
    interactions = doc["precision_threshold_interaction"]
    for gap, label, offset, color in (
        (0, "Exact", -0.07, COLORS["exact"]),
        (1, "Gap 1", 0.07, COLORS["relaxed"]),
    ):
        ratios = []
        for width in widths:
            suffix = f"d{gap}-k{width}"
            pair = doc["paired"][f"int4-{suffix}_vs_int8-{suffix}"]["gsm8k"]
            ratio = pair["completion_time_speedup"]
            joint = interactions[str(width)][f"gap{gap}_int4_vs_int8"]
            if not np.isclose(ratio["estimate"], joint):
                raise ValueError("Precision ratios differ between paired analyses")
            ratios.append(ratio)
        errorbar(speed, x + offset, ratios, fmt="o", label=label, color=color)
    errorbar(
        change, x,
        [interactions[str(width)]["relative_completion_speedup"] for width in widths],
        fmt="o", color="#474f61",
    )
    speed.set_ylabel("INT4 completion speed / INT8 speed")
    change.set_ylabel("Gap-1 speed ratio / exact speed ratio")
    speed.set_title("Middle-weight precision", loc="left")
    change.set_title("Effect of loosening verification", loc="left")
    speed.legend(frameon=False)
    for ax in (speed, change):
        ax.axhline(1, color="#59636b", ls="--", lw=0.85)
        ax.set_xticks(x, [str(w) for w in widths])
        ax.set_xlim(-0.40, 1.40)
        ax.set_xlabel("Hierarchy buffer cap (tokens)")
    fig.suptitle(f"Qwen3-8B on {doc['gpu'].removeprefix('NVIDIA ')} · 128 GSM8K questions")
    fig.tight_layout()
    save(fig, out / "middle-precision-width-gap.png")


def buffer_or_threshold(doc, out):
    buffer = doc["suite"] == "buffers"
    if (
        doc["suite"] not in {"buffers", "frontier"}
        or doc["model"] != "qwen3_8b"
        or doc["gpu"] != "NVIDIA RTX A6000"
    ):
        return
    keys = (
        [f"hier-k{w}" for w in (16, 32, 48, 64, 96)]
        if buffer
        else [f"hier-d{t}" for t in CODES]
    )
    if any("trace" not in doc["arms"][k] for k in keys):
        return
    x = [16, 32, 48, 64, 96] if buffer else DELTAS
    refs = ["direct-1"] * len(keys) if buffer else [f"direct-d{t}" for t in CODES]
    group = "gsm8k" if buffer else "all"
    trace = [doc["arms"][k]["trace"]["metrics"][group] for k in keys]
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.3))
    estimates = [
        doc["paired"][f"{k}_vs_{r}"][group]["completion_time_speedup"]
        for k, r in zip(keys, refs, strict=True)
    ]
    errorbar(axes[0], x, estimates, color=COLORS["RTX A6000"], marker="o")
    axes[0].axhline(1, color="#59636b", ls="--", lw=0.85)
    axes[0].set_ylabel("Completion speedup vs DFlash (×)")
    for ax, key, scale, label in [
        (axes[1], "accepted_per_check", 1, "Accepted tokens per BF16 check"),
        (axes[2], "bf16_acceptance", 100, "Proposed tokens accepted (%)"),
    ]:
        stats = [
            dict(estimate=t[key] * scale, paired_95pct=np.array(t[key + "_95"]) * scale)
            for t in trace
        ]
        errorbar(ax, x, stats, color=COLORS["RTX A6000"], marker="o")
        ax.set_ylabel(label)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xlabel("Buffer cap (tokens)" if buffer else "Allowed BF16 logit gap")
    fig.suptitle(
        "Qwen3-8B on RTX A6000 · "
        + ("GSM8K, logit gap 1" if buffer else "GSM8K and HumanEval, buffer 64")
    )
    fig.tight_layout()
    save(fig, out / ("a6000-buffers.png" if buffer else "a6000-acceptance.png"))


def batches(result, out):
    sizes = sorted(int(x) for x in result["sizes"])
    estimates = [result["sizes"][str(k)] for k in sizes]
    fig, (ax, rate) = plt.subplots(1, 2, figsize=(8.6, 3.5), sharex=True)
    errorbar(
        ax,
        sizes,
        [dict(estimate=r["primary"], paired_95pct=r["matched_95"]) for r in estimates],
        marker="o",
        color=COLORS["RTX A6000"],
    )
    ax.axhline(1, color="#59636b", ls="--", lw=0.85)
    ax.set_ylabel("Backlog speedup vs same-batch DFlash (×)")
    for field, method, color in [
        ("direct_s", "Direct DFlash", "#59636b"),
        ("hierarchy_s", "Hierarchy", COLORS["RTX A6000"]),
    ]:
        rates = [
            r["requests"] * len(r["orders"]) / sum(order[field] for order in r["orders"].values())
            for r in estimates
        ]
        rate.plot(sizes, rates, marker="o", label=method, color=color)
    rate.set_ylabel("Completed requests per second")
    rate.legend(frameon=False)
    for panel in (ax, rate):
        panel.set_xticks(sizes)
        panel.set_xlabel("Physical decode batch size")
    fig.suptitle("Qwen3-8B on RTX A6000 · exact decoding, 64-request backlog", fontsize=12)
    fig.tight_layout()
    save(fig, out / "a6000-batching.png")


def quality_thresholds(records, out):
    selected = [
        r
        for r in records
        if r.get("gpu") == "NVIDIA RTX A6000"
        and r.get("timed_suite") in {"frontier", "ifeval"}
    ]
    if not selected:
        return
    figure, axes = plt.subplots(
        1,
        len(selected),
        figsize=(4.15 * len(selected), 3.6),
        squeeze=False,
        sharey=True,
    )
    for ax, r in zip(axes.flat, selected, strict=True):
        math = r["task"] == "gsm8k"
        ref = "bf16" if math else "target"
        if ref not in r["summary"]:
            ref = "direct-d0"
        keys = (
            ["hier-d" + c for c in CODES]
            if math
            else ["hier-" + str(d) for d in DELTAS]
        )
        values = [r["paired"][key + "_vs_" + ref] for key in keys]
        errorbar(
            ax,
            DELTAS,
            [
                dict(
                    estimate=100 * v["difference"],
                    paired_95pct=100 * np.array(v["paired_95pct"]),
                )
                for v in values
            ],
            marker="o",
            color=COLORS["RTX A6000"],
        )
        ax.axhline(0, color="#59636b", ls="--", lw=0.85)
        ax.set_xticks(DELTAS)
        ax.set_xlabel("Allowed BF16 logit gap")
        title = (
            ("GSM8K" if math else "IFEval") + " · " + r["model"].split("_")[-1].upper()
        )
        baseline = "BF16" if ref in {"target", "bf16"} else "exact DFlash"
        ax.set_title(f"{title}\n{r['prompt_count']} prompts vs {baseline}", loc="left", fontsize=11)
    axes[0, 0].set_ylabel("Strict accuracy difference (percentage points)")
    figure.suptitle("RTX A6000 · paired quality differences at a 64-token buffer")
    figure.tight_layout()
    save(figure, out / "a6000-quality.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("summaries", type=Path, nargs="+")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.labelsize": 10,
        }
    )
    docs, quality = [], []
    for f in args.summaries:
        r = json.loads(f.read_text())
        if "suite" in r:
            r["historical"] = f.stem.endswith("-reference")
            docs.append(r)
        elif "sizes" in r:
            batches(r, args.out)
        elif "harness_revision" in r:
            quality.append(r)
    quality_thresholds(quality, args.out)
    for suite in ("frontier", "chat"):
        matched_frontier(docs, args.out, suite)
    for gpu in sorted({doc["gpu"] for doc in docs if doc["suite"] == "middle"}):
        middle([doc for doc in docs if doc["gpu"] == gpu], args.out)
    for doc in docs:
        buffer_or_threshold(doc, args.out)
        if doc["suite"] == "batch" and doc.get("manifest") == "standard":
            paper_batch_speeds(doc, args.out)
        if doc["suite"] == "middle-fp8":
            middle([doc], args.out, suite="middle-fp8")
        if doc["suite"] == "middle-factorial":
            middle_factorial(doc, args.out)
