"""Build the item 6 figure table from verified A6000 measurements and the L40S paper tables."""

import argparse
import csv
import json
from pathlib import Path

from poster.a6000_replica.plot import draw

ROOT = Path(__file__).resolve().parents[1]
POSTER = ROOT / "poster/a6000_replica"
MEASUREMENTS = ROOT / "experiments/engaging/a6000-replica-study/measurements"
PAPER = "33f1b5582c176e47d38a50320111cd06d63aa4b5"
TARGET = "b968826d9c46dd6066d109eabc6255188de91218"
BATCH_SIZES = (1, 2, 4, 8)
SUITES = {
    "standard": {
        "counts": {"gsm8k": 128, "humaneval": 128, "mbpp": 128, "chat": 80},
        "sha": "e68e4977b32fbbe382eb0dca34c999e6138664a22a7f5b94fcb3b90b6d3b27ed",
        "batch_file": "a6000-paper-batch.json", "batch_prompts": 256,
    },
    "ood": {
        "counts": {"svamp": 128, "bigcodebench": 128, "chat": 32, "translation": 32},
        "sha": "99fc0dd0f8a72045670663d73b72fe0b7c0d262ad4c4033432a258eeef309b06",
        "batch_file": "a6000-paper-ood-batch.json", "batch_prompts": 192,
    },
}
LABELS = {"gsm8k": "GSM8K", "humaneval": "HumanEval", "mbpp": "MBPP", "chat": "Chat",
          "svamp": "SVAMP", "bigcodebench": "BigCodeBench", "translation": "Translation", "all": "All"}


def verified_run(path, suite, command, prompts, n_arms):
    doc = json.loads(path.read_text())
    expected = {"source": PAPER, "gpu": "NVIDIA RTX A6000", "target_revision": TARGET,
                "model": "Qwen/Qwen3-8B", "manifest": suite, "manifest_sha256": SUITES[suite]["sha"],
                "suite": command, "prompts": prompts, "coverage": "completed native suite"}
    if any(doc.get(key) != val for key, val in expected.items()) or len(doc["arms"]) != n_arms:
        raise ValueError(f"Incomplete or mismatched paper panel: {path}")
    return doc


def read_suite(suite, measurements, paper_tables):
    cfg = SUITES[suite]
    counts = cfg["counts"]
    total = sum(counts.values())
    batch_n = cfg["batch_prompts"]
    serial = verified_run(measurements / f"a6000-paper-{suite}.json", suite, "table1", total, 12)
    batch = verified_run(measurements / cfg["batch_file"], suite, "batch", batch_n, 39)
    l40s_path = paper_tables / f"table_{suite}_12arms.csv"
    with l40s_path.open(newline="") as f:
        l40s = {r["arm"]: r for r in csv.DictReader(f)}
    if set(l40s) != set(serial["arms"]):
        raise ValueError(f"Serial arms differ from the paper on {suite}")
    rows = []

    def add(view, gpu, label, n, b, arm, control, estimate, lo, hi, source, tau=""):
        rows.append(dict(suite=suite, view=view, gpu=gpu, category=label, prompts=n, batch=b,
                         method="Hierarchy", delta=delta, arm=arm, reference=control, speedup=estimate,
                         speedup_lo=lo, speedup_hi=hi, tau_outer=tau, source=source,
                         manifest_sha256=cfg["sha"]))

    for delta, suffix, rounds in ((0, "d0", 3), (1, "d1", 4)):
        name = "hier_" + suffix
        arm = serial["arms"][name]
        for ds, n in {**counts, "all": total}.items():
            if arm["metrics"][ds]["prompts"] != n:
                raise ValueError(f"Wrong count for {ds}")
            ratio = arm["vs_stock_dflash"][ds]
            add("benchmark", "RTX A6000", LABELS[ds], n, 1, name, "direct_stock_d0",
                ratio["wall_speedup"], *ratio["wall_ci95"], serial["job"], arm["acceptance"][ds]["tau_outer"])
        ratio = arm["vs_threshold_matched_tuned_dflash"]["all"]
        add("hardware", "RTX A6000", "RTX A6000", total, 1, name, "direct_" + suffix,
            ratio["wall_speedup"], *ratio["wall_ci95"], serial["job"])
        published = l40s[name]
        add("hardware", "L40S", "L40S", total, 1, name, "direct_" + suffix,
            float(published["speedup_vs_matched_direct"]), float(published["speedup_vs_direct_ci_low"]),
            float(published["speedup_vs_direct_ci_high"]), l40s_path.name)
        for b in BATCH_SIZES:
            name_b = f"r{rounds}_hier_w8_int4_{suffix}_b{b}"
            stock = f"direct_stock_d0_b{b}"
            arm_b = batch["arms"][name_b]
            if arm_b["batch_size"] != b or batch["arms"][stock]["batch_size"] != b:
                raise ValueError(f"Unmatched batch controls for {name_b}")
            ratio = arm_b["vs_stock_dflash"]["all"]
            add("batch", "RTX A6000", str(b), batch_n, b, name_b, stock,
                ratio["wall_speedup"], *ratio["wall_ci95"], batch["job"])
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paper-tables", type=Path, default=ROOT / "experiments/tables/exp2_mlsys")
    p.add_argument("--measurements", type=Path, default=MEASUREMENTS)
    p.add_argument("--standard-only", action="store_true", help="Build the labeled interim figure.")
    args = p.parse_args()
    suites = ["standard"] if args.standard_only else ["standard", "ood"]
    rows = [row for suite in suites for row in read_suite(suite, args.measurements, args.paper_tables)]
    data = POSTER / "data"
    data.mkdir(parents=True, exist_ok=True)
    table = data / "table_a6000_replica.csv"
    pending = table.with_suffix(".tmp")
    with pending.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(table)
    print("Sources:", ", ".join(dict.fromkeys(str(row["source"]) for row in rows)))
    print("Rendered:", *draw(data, POSTER), sep="\n")
