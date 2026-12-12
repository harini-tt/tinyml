"""Summarize downloaded, timed measurements. Never fall back to paper data."""

import csv
from math import isclose
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sglang_engine.exp2_runner import delta_tag
from steve.utils import read_jsonl
from tools.plot_exp2_mlsys import load_arm_records_and_groups, paired_batch_throughput_ratio

LABELS = {
    "bf16": "BF16 greedy",
    "direct_stock_d0": "Stock DFlash",
    "direct_d0": "Tuned DFlash",
    "direct_d1": "Tuned DFlash (δ=1)",
    "hier_d0": "STEVE exact",
    "hier_d1": "STEVE lossy (δ=1)",
}


def save(path, rows, fig):
    with path.with_suffix(".csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}.csv and {path}.png", flush=True)


def speedup(data, summary, name, reference, batched):
    if reference not in data:
        return None, None, None
    if reference == name:
        return 1., 1., 1.
    if batched:
        ref, groups = data[reference]
        rows, other = data[name]
        pair = paired_batch_throughput_ratio(ref, groups, rows, other)["all"]
        return pair["wall_speedup"], *pair["wall_ci95"]
    pair = summary["paired"][f"{name}_vs_{reference}"]["all"]["completion_time_speedup"]
    ref_time = sum(row["latency_s"] for row in data[reference][0])
    measured = ref_time / sum(row["latency_s"] for row in data[name][0])
    if not isclose(measured, pair["estimate"]):
        raise ValueError(f"Summary disagrees with timed records: {name} vs {reference}")
    return measured, *pair["paired_95pct"]


def timing(out, job, summary):
    arms = job.arms()
    data = {name: load_arm_records_and_groups(out, name) for name in arms}
    batch = job.mode == "batch"
    rows = []
    print(f"\n{job.name} · Qwen3-8B · L40S · {len(next(iter(data.values()))[0])} paired prompts")
    print(f"{'Method':<32} {'seconds':>9} {'tok/s':>9} {'vs BF16':>9} {'vs DFlash':>11}")
    for name, arm in arms.items():
        records, groups = data[name]
        if batch:
            if not groups or [p for g in groups for p in g["prompt_ids"]] != [r["prompt_id"] for r in records]:
                raise ValueError(f"Missing or misaligned batch groups: {name}")
            seconds = sum(g["elapsed_s"] for g in groups)
        else:
            seconds = sum(r["latency_s"] for r in records)
        throughput = sum(r["completion_tokens"] for r in records) / seconds
        suffix = f"_b{arm.batch_size}" if batch else ""
        bf, lo, hi = speedup(data, summary, name, "bf16" + suffix, batch)
        direct = None
        if arm.hier_mode == "hier":
            tag = delta_tag(arm.delta)
            direct = (f"direct_w8_int8_d{tag}{suffix}" if batch else
                      "direct_ties" if name == "hier_ties" else f"direct_d{tag}")
        vs, low, high = speedup(data, summary, name, direct, batch)
        trace = summary["traces"].get(name, {}).get("all", {})
        label = LABELS.get(name, name)
        rows.append({
            "arm": name, "method": label, "prompts": len(records), "batch": arm.batch_size,
            "delta": arm.delta, "buffer": arm.buffer_cap if arm.hier_mode == "hier" else None,
            "seconds": seconds, "tokens_per_s": throughput,
            "vs_bf16": bf, "bf16_low": lo, "bf16_high": hi,
            "matched_direct": direct if vs else None, "vs_direct": vs, "direct_low": low, "direct_high": high,
            "accepted_per_check": trace.get("accepted_per_check"), "acceptance_pct": trace.get("keep_rate_pct"),
            "trace_mismatches": summary["trace_vs_timed"].get(name, {}).get("mismatched_count"),
        })
        matched = f"{vs:.2f}×" if vs else "—"
        print(f"{label:<32} {seconds:>9.2f} {throughput:>9.1f} {bf:>8.2f}× {matched:>11}")
    print("Speedup = control time / method time. DFlash comparisons use the same slack and batch size.")
    fig, ax = plt.subplots(figsize=(9, max(3, len(rows) * .39 + 1)))
    colors = ["#c85928" if arms[r["arm"]].hier_mode == "hier" else "#28668a" for r in rows]
    bars = ax.barh([r["method"] for r in rows], [r["vs_bf16"] for r in rows], color=colors)
    ax.bar_label(bars, fmt="%.2f×", padding=4)
    ax.invert_yaxis()
    ax.margins(x=.15)
    ax.axvline(1, color="#444444", linestyle=":", linewidth=1)
    ax.set(title=f"Qwen3-8B · L40S · {job.name} · {rows[0]['prompts']} prompts",
           xlabel="Completion-time speedup vs. greedy BF16 at the same batch size")
    save(out / "comparison", rows, fig)


def task_scores(out, arms):
    scores = {}
    for name in arms:
        records = read_jsonl(out / name / "records_graded.jsonl")
        grades = {}
        for r in records:
            if r["dataset"] in ("chat", "translation"):
                continue
            if not isinstance(r["correct"], bool):
                raise ValueError(f"Missing grade for {r['prompt_id']}")
            grades.setdefault(r["dataset"], []).append(r["correct"])
        scores[name] = {task: 100 * mean(values) for task, values in grades.items()}
    return scores


def accuracy(out, grades):
    rows = []
    tasks = ("gsm8k", "humaneval", "mbpp", "svamp", "bigcodebench")
    for arm, standard in grades["standard"].items():
        scores = {**standard, **grades["untouched"][arm]}
        avg = mean(scores[t] for t in tasks)
        rows.append({"arm": arm, **scores, "mean_pct": avg})
        print(f"{arm:<24} {avg:.2f}% five-task mean")
    bf = next(r["mean_pct"] for r in rows if r["arm"] == "bf16")
    for row in rows:
        row["change_vs_bf16_pp"] = row["mean_pct"] - bf
    fig, ax = plt.subplots(figsize=(8, max(3, .42 * len(rows))))
    ax.barh([r["arm"] for r in rows], [r["change_vs_bf16_pp"] for r in rows], color="#28668a")
    ax.set(xlabel="Mean accuracy change vs. BF16 (percentage points)", title="Five equally weighted tasks")
    save(out / "accuracy", rows, fig)


def profile(out, result):
    fig, ax = plt.subplots(figsize=(8, 4))
    rows = []
    for role in ("target", "replica"):
        curve = result[role]["points"]
        rows.extend({"role": role, **point} for point in curve)
        ax.plot([p["width"] for p in curve], [p["latency_s"] * 1000 for p in curve], ".-", label=role)
    ax.set(xlabel="Candidate tokens", ylabel="Median verification latency (ms)", title="Qwen3-8B · L40S")
    ax.legend()
    save(out / "latency", rows, fig)
