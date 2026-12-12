"""Consolidate Phase 1 + Phase 2 MLSys results and render publication figures & tables.

Outputs written to `.results/exp2_mlsys/` (git-ignored):
  - fig_bsz_scaling.{pdf,png}         (Item #5b: BSZ = 1, 2, 4, 8 throughput, speedup, tau & lanes)
  - fig_multibench_baselines.{pdf,png} (Items #2 & #7: 8 held-out benchmarks + q276 calibration check)
  - fig_quality_pareto.{pdf,png}      (Item #5a: Graded task accuracy & BF16 <=0.25 nat fidelity vs speedup)
  - mlsys_summary.json                (Machine-readable consolidated metrics, CIs, accuracies, fidelity)
  - table_*.csv & TABLES.md           (Paper-ready CSV and Markdown tables)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmarks.datasets import CODE_DATASETS, export_humaneval, import_humaneval
from steve.utils import read_jsonl
from sglang_engine.exp2_runner import summarize_speculative_records
from tools.engaging_stats import comparison

ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / ".results"
DEFAULT_OUT = RESULTS_ROOT / "exp2_mlsys"

ARM_LABELS = {
    "bf16": "BF16 AR",
    "direct_stock_d0": "Stock DFlash (BF16, δ=0)",
    "direct_d0": "Tuned DFlash (W8/INT8, δ=0)",
    "direct_ties": "Tuned DFlash (δ=1e-4)",
    "direct_d05": "DFlash + Lossy (δ=0.5)",
    "direct_d1": "DFlash + Lossy (δ=1.0)",
    "quantspec_g8": "QuantSpec (STANDALONE γ=8)",
    "replica_dflash": "Unchecked 4-bit + DFlash",
    "hier_d0": "Ours (Hier, δ=0)",
    "hier_ties": "Ours (Hier, δ=1e-4)",
    "hier_d05": "Ours (Hier, δ=0.5)",
    "hier_d1": "Ours (Hier, δ=1.0)",
}

TABLE1_ORDER = (
    "bf16",
    "direct_stock_d0",
    "quantspec_g8",
    "direct_d0",
    "direct_ties",
    "direct_d05",
    "direct_d1",
    "replica_dflash",
    "hier_d0",
    "hier_ties",
    "hier_d05",
    "hier_d1",
)

COLORS = {
    "bf16": "#4B5563",
    "direct_stock_d0": "#9CA3AF",
    "quantspec_g8": "#D97706",
    "direct_d0": "#2563EB",
    "direct_ties": "#3B82F6",
    "direct_d05": "#60A5FA",
    "direct_d1": "#93C5FD",
    "replica_dflash": "#DC2626",
    "hier_d0": "#059669",
    "hier_ties": "#10B981",
    "hier_d05": "#0D9488",
    "hier_d1": "#7C3AED",
}


def load_arm_records_and_groups(run_dir: Path, arm: str) -> tuple[list[dict], list[dict] | None]:
    """Load graded records if available, else raw records, plus batch groups if present."""
    arm_dir = run_dir / arm
    graded_path = arm_dir / "records_graded.jsonl"
    raw_path = arm_dir / "records.jsonl"
    path = graded_path if graded_path.exists() else raw_path
    if not path.exists():
        return [], None
    rows = read_jsonl(path)
    groups_path = arm_dir / "groups.json"
    groups = json.loads(groups_path.read_text()) if groups_path.exists() else None
    return rows, groups


def grade_run_code_tasks(
    run_dir: Path,
    manifest_path: Path,
    *,
    arms: list[str] | None = None,
    modal_env: str = "main",
    modal_profile: str | None = None,
) -> dict[str, dict]:
    """Export ungraded code tasks per arm, run isolated Modal CPU grading, and import results."""
    manifest_rows = read_jsonl(manifest_path)
    code_tasks = [r for r in manifest_rows if r["dataset"] in CODE_DATASETS]
    if not code_tasks:
        return {}

    summary_path = run_dir / "summary.json"
    if arms is None:
        if summary_path.exists():
            arms = json.loads(summary_path.read_text()).get("arms", [])
        else:
            arms = sorted(
                p.name for p in run_dir.iterdir() if p.is_dir() and (p / "records.jsonl").exists()
            )

    exports_root = run_dir / "grade_exports"
    grades_root = run_dir / "grades"
    exports_root.mkdir(parents=True, exist_ok=True)
    grades_root.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    for arm in arms:
        arm_dir = run_dir / arm
        raw_records = arm_dir / "records.jsonl"
        if not raw_records.exists():
            continue
        graded_records = arm_dir / "records_graded.jsonl"
        grade_file = grades_root / f"{arm}.jsonl"
        export_dir = exports_root / arm

        if not export_dir.exists():
            export_humaneval(str(raw_records), str(manifest_path), str(export_dir))

        if not grade_file.exists():
            cmd = [
                "uv",
                "run",
                "--locked",
                "modal",
                "run",
                "--env",
                modal_env,
                "scripts/modal_b200.py::grade_humaneval",
                "--export",
                str(export_dir),
                "--output",
                str(grade_file),
            ]
            env = None
            if modal_profile:
                import os

                env = {**os.environ, "MODAL_PROFILE": modal_profile}
            subprocess.run(cmd, cwd=ROOT, check=True, env=env)

        if not graded_records.exists():
            import_humaneval(str(raw_records), str(grade_file), str(graded_records))

        rows = read_jsonl(graded_records)
        by_ds: dict[str, list[bool]] = defaultdict(list)
        for r in rows:
            if r["dataset"] in CODE_DATASETS and isinstance(r.get("correct"), bool):
                by_ds[r["dataset"]].append(r["correct"])
        results[arm] = {
            ds: {"n": len(vals), "passed": sum(vals), "accuracy": sum(vals) / len(vals)}
            for ds, vals in sorted(by_ds.items())
        }
    return results


def fidelity_stats(div_entry: dict | None) -> dict | None:
    """Compute exact match % and <=0.25 nat fidelity % from a divergence summary entry."""
    if not div_entry or not div_entry.get("prompts"):
        return None
    n = div_entry["prompts"]
    identical = div_entry.get("identical", 0)
    near_tie = div_entry.get("near_tie", 0)
    length_only = div_entry.get("length_only", 0)
    clear = div_entry.get("clear", 0)
    within_025 = identical + near_tie + length_only
    return {
        "prompts": n,
        "identical": identical,
        "near_tie": near_tie,
        "length_only": length_only,
        "clear": clear,
        "exact_pct": 100.0 * identical / n,
        "within_025_pct": 100.0 * within_025 / n,
    }


def consolidate_table1_suite(
    base_dir: Path,
    topup_dir: Path | None = None,
) -> dict:
    """Consolidate a 12-arm Table 1 suite (optionally merging a same-card top-up run)."""
    base_sum = json.loads((base_dir / "summary.json").read_text())
    top_sum = json.loads((topup_dir / "summary.json").read_text()) if topup_dir and (topup_dir / "summary.json").exists() else None

    # Load records per arm from base_dir or topup_dir.
    base_records: dict[str, list[dict]] = {}
    base_metrics: dict[str, dict] = {}
    top_records: dict[str, list[dict]] = {}
    top_metrics: dict[str, dict] = {}

    for arm in base_sum.get("arms", []):
        rows, groups = load_arm_records_and_groups(base_dir, arm)
        if rows:
            base_records[arm] = rows
            base_metrics[arm] = summarize_speculative_records(rows, groups)

    if top_sum is not None:
        for arm in top_sum.get("arms", []):
            rows, groups = load_arm_records_and_groups(topup_dir, arm)
            if rows:
                top_records[arm] = rows
                top_metrics[arm] = summarize_speculative_records(rows, groups)

    # Same-card paired bootstrap speedups: use base_records["bf16"] for base arms and
    # top_records["bf16"] for top-up-only arms so every speedup is strictly same-GPU!
    arms_out: dict[str, dict] = {}
    traces = dict(base_sum.get("traces", {}))
    if top_sum is not None:
        traces.update(top_sum.get("traces", {}))

    div_summary = dict(base_sum.get("divergence_summary") or {})
    if top_sum is not None and top_sum.get("divergence_summary"):
        for k, v in top_sum["divergence_summary"].items():
            if k not in div_summary:
                div_summary[k] = v

    present_arms = [a for a in TABLE1_ORDER if a in base_records or a in top_records]
    for arm in present_arms:
        # Prefer base_records for the original 8 arms so original Phase 1 numbers stay exact,
        # and top_records for newly added arms.
        in_base = arm in base_records
        rec = base_records[arm] if in_base else top_records[arm]
        met = base_metrics[arm] if in_base else top_metrics[arm]
        ref_bf16 = base_records.get("bf16") if in_base else top_records.get("bf16", base_records.get("bf16"))

        vs_bf16 = None
        if arm != "bf16" and ref_bf16 is not None:
            vs_bf16 = comparison(ref_bf16, rec)

        # Matched direct baseline on same card where possible.
        matched_direct_map = {
            "hier_d0": "direct_d0",
            "hier_ties": "direct_ties",
            "hier_d05": "direct_d05",
            "hier_d1": "direct_d1",
        }
        vs_direct = None
        d_name = matched_direct_map.get(arm)
        if d_name:
            if in_base and d_name in base_records:
                vs_direct = comparison(base_records[d_name], rec)
            elif not in_base and d_name in top_records:
                vs_direct = comparison(top_records[d_name], rec)
            elif d_name in base_records:
                vs_direct = comparison(base_records[d_name], rec)

        arms_out[arm] = {
            "label": ARM_LABELS.get(arm, arm),
            "source_run": base_dir.name if in_base else topup_dir.name,
            "metrics": met,
            "trace": traces.get(arm),
            "vs_bf16": vs_bf16,
            "vs_matched_direct": vs_direct,
            "fidelity": fidelity_stats(div_summary.get(arm)) if arm != "bf16" else {
                "prompts": met["all"]["prompts"],
                "identical": met["all"]["prompts"],
                "near_tie": 0,
                "length_only": 0,
                "clear": 0,
                "exact_pct": 100.0,
                "within_025_pct": 100.0,
            },
        }

    return {
        "prompts": base_sum["prompts"],
        "manifest": base_sum["manifest"],
        "arms": arms_out,
    }


def paired_batch_throughput_ratio(
    ref_rows: list[dict],
    ref_groups: list[dict],
    cand_rows: list[dict],
    cand_groups: list[dict],
    *,
    draws: int = 2000,
    seed: int = 42,
) -> dict[str, dict]:
    """Stratified paired bootstrap of throughput ratio (cand tok/s) / (ref tok/s) across batch groups."""
    ref_tok_by_pid = {r["prompt_id"]: r["completion_tokens"] for r in ref_rows}
    cand_tok_by_pid = {r["prompt_id"]: r["completion_tokens"] for r in cand_rows}

    ref_by_key = {tuple(g["prompt_ids"]): g for g in ref_groups}
    cand_by_key = {tuple(g["prompt_ids"]): g for g in cand_groups}
    shared_keys = sorted(set(ref_by_key) & set(cand_by_key))

    # Fallback if block_unit differed (4 vs 8): aggregate to dataset-homogeneous 8-prompt super-blocks by prompt set.
    if len(shared_keys) != len(ref_by_key) or len(shared_keys) != len(cand_by_key):
        # Compute per-dataset and overall ungrouped stratified bootstrap over prompts' group share.
        out = {}
        by_ds_ref: dict[str, list[dict]] = defaultdict(list)
        by_ds_cand: dict[str, list[dict]] = defaultdict(list)
        for g in ref_groups:
            by_ds_ref[g["dataset"]].append(g)
        for g in cand_groups:
            by_ds_cand[g["dataset"]].append(g)

        rng = np.random.default_rng(seed)
        datasets = sorted(set(by_ds_ref) & set(by_ds_cand))
        all_r_tok_boot = np.zeros(draws + 1)
        all_r_wall_boot = np.zeros(draws + 1)
        all_c_tok_boot = np.zeros(draws + 1)
        all_c_wall_boot = np.zeros(draws + 1)
        for ds in datasets:
            rg = by_ds_ref[ds]
            cg = by_ds_cand[ds]
            r_tok = np.array([sum(ref_tok_by_pid[p] for p in g["prompt_ids"]) for g in rg], dtype=float)
            r_wall = np.array([g["elapsed_s"] for g in rg], dtype=float)
            c_tok = np.array([sum(cand_tok_by_pid[p] for p in g["prompt_ids"]) for g in cg], dtype=float)
            c_wall = np.array([g["elapsed_s"] for g in cg], dtype=float)
            idx_r = rng.integers(0, len(rg), size=(draws, len(rg)))
            idx_c = rng.integers(0, len(cg), size=(draws, len(cg)))
            rt = np.r_[r_tok.sum(), r_tok[idx_r].sum(axis=1)]
            rw = np.r_[r_wall.sum(), r_wall[idx_r].sum(axis=1)]
            ct = np.r_[c_tok.sum(), c_tok[idx_c].sum(axis=1)]
            cw = np.r_[c_wall.sum(), c_wall[idx_c].sum(axis=1)]
            ratio = (ct / cw) / (rt / rw)
            wall_ratio = rw / cw
            low, high = np.quantile(ratio[1:], [0.025, 0.975])
            w_low, w_high = np.quantile(wall_ratio[1:], [0.025, 0.975])
            out[ds] = {
                "estimate": float(ratio[0]),
                "ci95": [float(low), float(high)],
                "wall_speedup": float(wall_ratio[0]),
                "wall_ci95": [float(w_low), float(w_high)],
            }
            all_r_tok_boot += rt
            all_r_wall_boot += rw
            all_c_tok_boot += ct
            all_c_wall_boot += cw
        ratio_all = (all_c_tok_boot / all_c_wall_boot) / (all_r_tok_boot / all_r_wall_boot)
        wall_all = all_r_wall_boot / all_c_wall_boot
        low, high = np.quantile(ratio_all[1:], [0.025, 0.975])
        w_low, w_high = np.quantile(wall_all[1:], [0.025, 0.975])
        out["all"] = {
            "estimate": float(ratio_all[0]),
            "ci95": [float(low), float(high)],
            "wall_speedup": float(wall_all[0]),
            "wall_ci95": [float(w_low), float(w_high)],
        }
        return out

    by_ds: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for key in shared_keys:
        by_ds[ref_by_key[key]["dataset"]].append(key)

    out: dict[str, dict] = {}
    for scope, parts in [("all", list(by_ds.values()))] + [(ds, [keys]) for ds, keys in sorted(by_ds.items())]:
        keys = [k for part in parts for k in part]
        rng = np.random.default_rng(seed)
        offset = 0
        samples = []
        for part in parts:
            samples.append(offset + rng.integers(0, len(part), size=(draws, len(part))))
            offset += len(part)
        resampled = np.concatenate(samples, axis=1)

        r_tok = np.array([sum(ref_tok_by_pid[p] for p in k) for k in keys], dtype=float)
        r_wall = np.array([ref_by_key[k]["elapsed_s"] for k in keys], dtype=float)
        c_tok = np.array([sum(cand_tok_by_pid[p] for p in k) for k in keys], dtype=float)
        c_wall = np.array([cand_by_key[k]["elapsed_s"] for k in keys], dtype=float)

        rt = np.r_[r_tok.sum(), r_tok[resampled].sum(axis=1)]
        rw = np.r_[r_wall.sum(), r_wall[resampled].sum(axis=1)]
        ct = np.r_[c_tok.sum(), c_tok[resampled].sum(axis=1)]
        cw = np.r_[c_wall.sum(), c_wall[resampled].sum(axis=1)]

        ratio = (ct / cw) / (rt / rw)
        wall_ratio = rw / cw
        low, high = np.quantile(ratio[1:], [0.025, 0.975])
        w_low, w_high = np.quantile(wall_ratio[1:], [0.025, 0.975])
        out[scope] = {
            "estimate": float(ratio[0]),
            "ci95": [float(low), float(high)],
            "wall_speedup": float(wall_ratio[0]),
            "wall_ci95": [float(w_low), float(w_high)],
        }
    return out


def canonical_batch_arm_name(name: str) -> str:
    """Normalize Phase 1 exact batch arm names (`_w8_int8_b1`) to Phase 2 (`_w8_int8_d0_b1`)."""
    for prefix in ("direct_w8_int8_b", "r3_hier_w8_int4_b"):
        if name.startswith(prefix):
            b = name[len(prefix) :]
            stem = prefix[:-2]
            return f"{stem}_d0_b{b}"
    if name == "hier_full_b1":
        return "hier_full_d0_b1"
    return name


def consolidate_batch_suite(run_dirs: list[Path]) -> dict:
    """Merge one or more batch sweep directories (e.g. d0 + lossy, or Phase 1 B=1..4 + Phase 2 B=8/lossy)."""
    loaded_rows: dict[str, list[dict]] = {}
    loaded_groups: dict[str, list[dict]] = {}
    loaded_metrics: dict[str, dict] = {}
    loaded_traces: dict[str, dict] = {}
    loaded_source: dict[str, str] = {}
    panel_prompts = 0

    for rdir in run_dirs:
        if not rdir or not (rdir / "summary.json").exists():
            continue
        s = json.loads((rdir / "summary.json").read_text())
        panel_prompts = max(panel_prompts, s.get("panel_prompts", 0))
        traces = s.get("traces", {})
        for raw_arm in s.get("arms", []):
            canon = canonical_batch_arm_name(raw_arm)
            rows, groups = load_arm_records_and_groups(rdir, raw_arm)
            if not rows or groups is None:
                continue
            # Earlier dirs in `run_dirs` take precedence for already-present canonical arms,
            # EXCEPT if a later dir provides a newer complete B=1..8 sweep on the same panel.
            if canon not in loaded_rows:
                loaded_rows[canon] = rows
                loaded_groups[canon] = groups
                loaded_metrics[canon] = summarize_speculative_records(rows, groups)
                loaded_source[canon] = rdir.name
                if raw_arm in traces:
                    loaded_traces[canon] = traces[raw_arm]

    # Compute paired throughput speedups vs BF16 (at same B) and vs matched-delta Direct (at same B).
    comparisons_vs_direct: dict[str, dict] = {}
    comparisons_vs_bf16: dict[str, dict] = {}

    for b in (1, 2, 4, 8):
        bf16_name = f"bf16_b{b}"
        for cand in list(loaded_rows):
            if cand.endswith(f"_b{b}") and cand != bf16_name and bf16_name in loaded_rows:
                comparisons_vs_bf16[cand] = paired_batch_throughput_ratio(
                    loaded_rows[bf16_name],
                    loaded_groups[bf16_name],
                    loaded_rows[cand],
                    loaded_groups[cand],
                )
        for tag, hier_prefix in (("0", "r3_hier_w8_int4"), ("05", "r4_hier_w8_int4"), ("1", "r4_hier_w8_int4")):
            h_name = f"{hier_prefix}_d{tag}_b{b}"
            d_name = f"direct_w8_int8_d{tag}_b{b}"
            if h_name in loaded_rows and d_name in loaded_rows:
                comparisons_vs_direct[h_name] = paired_batch_throughput_ratio(
                    loaded_rows[d_name],
                    loaded_groups[d_name],
                    loaded_rows[h_name],
                    loaded_groups[h_name],
                )

    return {
        "panel_prompts": panel_prompts,
        "arms": {
            arm: {
                "source_run": loaded_source[arm],
                "metrics": loaded_metrics[arm],
                "trace": loaded_traces.get(arm),
                "vs_bf16": comparisons_vs_bf16.get(arm),
                "vs_matched_direct": comparisons_vs_direct.get(arm),
            }
            for arm in sorted(loaded_metrics)
        },
    }


def setup_matplotlib_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 220,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
    return plt


def plot_bsz_scaling(std_batch: dict, ood_batch: dict, out_dir: Path) -> list[Path]:
    """Render Item #5b: 2x3 multi-panel figure across BSZ = 1, 2, 4, 8 (Standard + OOD)."""
    plt = setup_matplotlib_style()

    suites = []
    if std_batch["arms"]:
        suites.append(("Standard Held-Out Suite (256 prompts: GSM8K, HumanEval, MBPP, MT-Bench)", std_batch, ("gsm8k", "humaneval", "mbpp", "chat")))
    if ood_batch["arms"]:
        suites.append(("Untouched OOD Suite (192 prompts: SVAMP, BigCodeBench, Chat, Translation)", ood_batch, ("svamp", "bigcodebench", "chat", "translation")))
    if not suites:
        return []

    nrows = len(suites)
    fig, axes = plt.subplots(nrows, 3, figsize=(15.5, 4.6 * nrows), squeeze=False)
    bsz_vals = [1, 2, 4, 8]
    x_pos = np.arange(len(bsz_vals))

    series_specs = [
        ("BF16 AR", lambda b: f"bf16_b{b}", "#4B5563", "o", "-", 1.8),
        ("Direct DFlash (δ=0)", lambda b: f"direct_w8_int8_d0_b{b}", "#2563EB", "s", "--", 1.8),
        ("DFlash + Lossy (δ=0.5)", lambda b: f"direct_w8_int8_d05_b{b}", "#60A5FA", "s", ":", 1.5),
        ("DFlash + Lossy (δ=1.0)", lambda b: f"direct_w8_int8_d1_b{b}", "#93C5FD", "s", "-.", 1.5),
        ("Ours: Exact Hier r3 (δ=0)", lambda b: f"r3_hier_w8_int4_d0_b{b}", "#059669", "D", "-", 2.4),
        ("Ours: Lossy Hier r4 (δ=0.5)", lambda b: f"r4_hier_w8_int4_d05_b{b}", "#0D9488", "^", "-", 2.2),
        ("Ours: Lossy Hier r4 (δ=1.0)", lambda b: f"r4_hier_w8_int4_d1_b{b}", "#7C3AED", "v", "-", 2.2),
        ("Unchecked 4-bit + DFlash", lambda b: f"replica_dflash_w8_int4_b{b}", "#DC2626", "x", "--", 1.6),
    ]

    for row_idx, (suite_title, suite_data, ds_tuple) in enumerate(suites):
        arms = suite_data["arms"]
        ax_a, ax_b, ax_c = axes[row_idx]

        # Panel A: Aggregate Throughput (tok/s) vs Batch Size
        for label, name_fn, color, marker, ls, lw in series_specs:
            xs, ys = [], []
            for xi, b in enumerate(bsz_vals):
                aname = name_fn(b)
                if aname in arms:
                    xs.append(xi)
                    ys.append(arms[aname]["metrics"]["all"]["tok_per_s"])
            if xs:
                ax_a.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=5.5)
        ax_a.set_xticks(x_pos, [str(b) for b in bsz_vals])
        ax_a.set_xlabel("Batch Size (BSZ)")
        ax_a.set_ylabel("Aggregate Throughput (tok/s)")
        ax_a.set_title(f"Panel A ({'Standard' if 'Standard' in suite_title else 'OOD'}): Throughput vs BSZ")
        if row_idx == 0:
            ax_a.legend(loc="upper left", frameon=True, framealpha=0.9, ncol=1, fontsize=7.2)

        # Panel B: Speedup vs Matched-delta Direct DFlash (overall + Math/Code/Chat)
        ax_b.axhline(1.0, color="#111827", linestyle="--", linewidth=1.1, alpha=0.75, label="1.0× Matched Direct Parity")
        delta_curves = [
            ("Overall (δ=0, r3)", "0", "r3_hier_w8_int4", "all", "#059669", "D", "-", 2.4, True),
            ("Overall (δ=0.5, r4)", "05", "r4_hier_w8_int4", "all", "#0D9488", "^", "-", 2.2, True),
            ("Overall (δ=1.0, r4)", "1", "r4_hier_w8_int4", "all", "#7C3AED", "v", "-", 2.2, True),
        ]
        # Add domain breakdown at exact delta=0 (Math, Code, Chat)
        math_ds = "gsm8k" if "gsm8k" in ds_tuple else "svamp"
        code_ds = "humaneval" if "humaneval" in ds_tuple else "bigcodebench"
        delta_curves.extend([
            (f"{math_ds.upper()} (δ=0)", "0", "r3_hier_w8_int4", math_ds, "#16A34A", "o", "--", 1.3, False),
            (f"{code_ds.capitalize()} (δ=0)", "0", "r3_hier_w8_int4", code_ds, "#2563EB", "s", ":", 1.3, False),
            ("Chat (δ=0)", "0", "r3_hier_w8_int4", "chat", "#D97706", "P", "-.", 1.3, False),
        ])

        for label, tag, h_pref, scope, color, marker, ls, lw, show_ci in delta_curves:
            xs, ys, lows, highs = [], [], [], []
            for xi, b in enumerate(bsz_vals):
                h_name = f"{h_pref}_d{tag}_b{b}"
                comp = arms.get(h_name, {}).get("vs_matched_direct", {})
                if comp and scope in comp:
                    xs.append(xi)
                    ys.append(comp[scope]["estimate"])
                    lows.append(comp[scope]["ci95"][0])
                    highs.append(comp[scope]["ci95"][1])
            if xs:
                ax_b.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=5.2)
                if show_ci:
                    ax_b.fill_between(xs, lows, highs, color=color, alpha=0.14)

        ax_b.set_xticks(x_pos, [str(b) for b in bsz_vals])
        ax_b.set_xlabel("Batch Size (BSZ)")
        ax_b.set_ylabel("Speedup vs Matched-δ Direct DFlash (×)")
        ax_b.set_title(f"Panel B ({'Standard' if 'Standard' in suite_title else 'OOD'}): Speedup vs Matched Direct")
        ax_b.legend(loc="best", frameon=True, framealpha=0.9, fontsize=7.0, ncol=2)

        # Panel C: Acceptance Length (tau_outer, tau_inner, tau_direct) & Active Lanes
        ax_c2 = ax_c.twinx()
        ax_c2.spines["top"].set_visible(False)
        ax_c2.grid(False)

        tau_specs = [
            ("τ_outer (Hier r3, δ=0)", lambda b: f"r3_hier_w8_int4_d0_b{b}", "tau_outer", "#059669", "D", "-"),
            ("τ_outer (Hier r4, δ=0.5)", lambda b: f"r4_hier_w8_int4_d05_b{b}", "tau_outer", "#0D9488", "^", "-"),
            ("τ_outer (Hier r4, δ=1.0)", lambda b: f"r4_hier_w8_int4_d1_b{b}", "tau_outer", "#7C3AED", "v", "-"),
            ("τ_inner (Replica, δ=0)", lambda b: f"r3_hier_w8_int4_d0_b{b}", "tau_inner", "#10B981", "o", "--"),
            ("τ_direct (Direct, δ=0)", lambda b: f"direct_w8_int8_d0_b{b}", "tau_direct", "#2563EB", "s", ":"),
        ]
        lines_c = []
        for label, name_fn, kind, color, marker, ls in tau_specs:
            xs, ys = [], []
            for xi, b in enumerate(bsz_vals):
                aname = name_fn(b)
                if aname not in arms:
                    continue
                if kind == "tau_direct":
                    val = arms[aname]["metrics"]["all"].get("tau")
                else:
                    tr = arms[aname].get("trace") or {}
                    val = (tr.get("all") or {}).get(kind)
                if val is not None:
                    xs.append(xi)
                    ys.append(val)
            if xs:
                (ln,) = ax_c.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=1.9, markersize=5.0)
                lines_c.append(ln)

        lane_xs, lane_ys = [], []
        for xi, b in enumerate(bsz_vals):
            tr = (arms.get(f"r3_hier_w8_int4_d0_b{b}", {}).get("trace") or {}).get("all") or {}
            if "mean_active_lanes" in tr:
                lane_xs.append(xi)
                lane_ys.append(tr["mean_active_lanes"])
        if lane_xs:
            (ln_l,) = ax_c2.plot(
                lane_xs, lane_ys, label="Active Lanes (r3, δ=0)", color="#D97706", marker="P", linestyle="-.", linewidth=1.8
            )
            lines_c.append(ln_l)

        ax_c.set_xticks(x_pos, [str(b) for b in bsz_vals])
        ax_c.set_xlabel("Batch Size (BSZ)")
        ax_c.set_ylabel("Accepted Tokens per Verify (τ)")
        ax_c2.set_ylabel("Mean Active Lanes", color="#B45309")
        ax_c2.set_ylim(0, 8.8)
        ax_c.set_title(f"Panel C ({'Standard' if 'Standard' in suite_title else 'OOD'}): Acceptance τ & Active Lanes")
        ax_c.legend(lines_c, [l.get_label() for l in lines_c], loc="upper left", frameon=True, framealpha=0.9, fontsize=6.8)

    fig.suptitle("Hierarchical Speculative Decoding Across Batch Sizes (BSZ = 1, 2, 4, 8) on NVIDIA L40S · Qwen3-8B", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()

    saved = []
    for ext in ("pdf", "png"):
        p = out_dir / f"fig_bsz_scaling.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def plot_multibench_baselines(
    std_t1: dict | None,
    ood_t1: dict | None,
    qcal_t1: dict | None,
    out_dir: Path,
) -> list[Path]:
    """Render Items #2 & #7: Speedup over BF16 & Outer Acceptance Length across 8 held-out benchmarks + q276 check."""
    plt = setup_matplotlib_style()

    bench_specs = []
    if std_t1:
        bench_specs.extend([
            ("GSM8K\n(128, 0% q276)", std_t1, "gsm8k"),
            ("HumanEval\n(128, 0% q276)", std_t1, "humaneval"),
            ("MBPP\n(128, 0% q276)", std_t1, "mbpp"),
            ("MT-Bench Chat\n(80, 0% q276)", std_t1, "chat"),
        ])
    if ood_t1:
        bench_specs.extend([
            ("SVAMP\n(128, OOD)", ood_t1, "svamp"),
            ("BigCodeBench\n(128, OOD)", ood_t1, "bigcodebench"),
            ("SpecBench Chat\n(32, OOD)", ood_t1, "chat"),
            ("Translation\n(32, OOD)", ood_t1, "translation"),
        ])
    if qcal_t1:
        bench_specs.append(("QuantCal-128\n[100% in q276]", qcal_t1, "all"))
    if not bench_specs:
        return []

    arms_to_plot = [
        "direct_stock_d0",
        "quantspec_g8",
        "direct_d0",
        "direct_d05",
        "direct_d1",
        "hier_d0",
        "hier_ties",
        "hier_d05",
        "hier_d1",
        "replica_dflash",
    ]
    arms_to_plot = [
        a for a in arms_to_plot
        if any(a in suite["arms"] for _, suite, _ in bench_specs)
    ]

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(16.5, 8.8), sharex=True)
    n_bench = len(bench_specs)
    n_arms = len(arms_to_plot)
    width = min(0.82 / max(1, n_arms), 0.085)
    x = np.arange(n_bench)

    for idx, arm in enumerate(arms_to_plot):
        offset = (idx - (n_arms - 1) / 2.0) * width
        speedups = []
        taus = []
        yerr_low = []
        yerr_high = []
        for _, suite, ds_key in bench_specs:
            arm_data = suite["arms"].get(arm)
            if not arm_data:
                speedups.append(np.nan)
                yerr_low.append(0.0)
                yerr_high.append(0.0)
                taus.append(np.nan)
                continue
            vs_b = (arm_data.get("vs_bf16") or {}).get(ds_key)
            if vs_b:
                est = vs_b["completion_time_speedup"]["estimate"]
                lo, hi = vs_b["completion_time_speedup"]["paired_95pct"]
                speedups.append(est)
                yerr_low.append(max(0.0, est - lo))
                yerr_high.append(max(0.0, hi - est))
            else:
                speedups.append(np.nan)
                yerr_low.append(0.0)
                yerr_high.append(0.0)

            tr = arm_data.get("trace")
            if tr and ds_key in tr and tr[ds_key].get("tau_outer") is not None:
                taus.append(tr[ds_key]["tau_outer"])
            else:
                met_ds = arm_data["metrics"].get(ds_key, {})
                taus.append(met_ds.get("tau") or np.nan)

        ax_top.bar(
            x + offset,
            speedups,
            width=width * 0.92,
            label=ARM_LABELS.get(arm, arm),
            color=COLORS.get(arm, "#6B7280"),
            edgecolor="white",
            linewidth=0.4,
            yerr=[yerr_low, yerr_high],
            error_kw={"elinewidth": 0.7, "ecolor": "#1F2937", "capsize": 1.3},
        )
        ax_bot.bar(
            x + offset,
            taus,
            width=width * 0.92,
            label=ARM_LABELS.get(arm, arm),
            color=COLORS.get(arm, "#6B7280"),
            edgecolor="white",
            linewidth=0.4,
        )

    ax_top.axhline(1.0, color="#374151", linestyle="--", linewidth=1.0, label="BF16 AR (1.0×)")
    if qcal_t1 and len(bench_specs) >= 2:
        ax_top.axvline(len(bench_specs) - 1.5, color="#9CA3AF", linestyle="-.", linewidth=1.1)
        ax_bot.axvline(len(bench_specs) - 1.5, color="#9CA3AF", linestyle="-.", linewidth=1.1)

    ax_top.set_ylabel("Completion-Time Speedup over BF16 (×)")
    ax_top.set_title("Panel A: End-to-End Speedup Across 8 Held-Out Benchmarks + Calibration-Included Reference (B = 1, L40S)")
    ax_top.legend(loc="upper left", ncol=4, frameon=True, framealpha=0.92, fontsize=7.6)

    ax_bot.set_ylabel("Outer Verify Acceptance Length τ (tokens)")
    ax_bot.set_title("Panel B: Outer BF16 / Verifier Acceptance Length τ Across Benchmarks (B = 1)")
    ax_bot.set_xticks(x, [b[0] for b in bench_specs])

    fig.tight_layout()
    saved = []
    for ext in ("pdf", "png"):
        p = out_dir / f"fig_multibench_baselines.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def plot_quality_pareto(
    std_t1: dict | None,
    ood_t1: dict | None,
    out_dir: Path,
) -> list[Path]:
    """Render Item #5a: Graded Task Accuracy & BF16 Logit Fidelity (<=0.25 nat) vs Speedup."""
    plt = setup_matplotlib_style()

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2))
    ax_std, ax_ood, ax_fid = axes

    pareto_arms = [
        "bf16",
        "direct_stock_d0",
        "quantspec_g8",
        "direct_d0",
        "direct_ties",
        "direct_d05",
        "direct_d1",
        "hier_d0",
        "hier_ties",
        "hier_d05",
        "hier_d1",
        "replica_dflash",
    ]

    def _scored_macro_acc(arm_data: dict, scored_datasets: tuple[str, ...]) -> float | None:
        vals = []
        for ds in scored_datasets:
            acc = arm_data["metrics"].get(ds, {}).get("accuracy")
            if acc is None:
                return None
            vals.append(100.0 * acc)
        return float(np.mean(vals)) if vals else None

    # Panel A: Standard Graded Accuracy (GSM8K + HumanEval + MBPP) vs Speedup
    if std_t1:
        bf16_acc = _scored_macro_acc(std_t1["arms"]["bf16"], ("gsm8k", "humaneval", "mbpp")) if "bf16" in std_t1["arms"] else None
        if bf16_acc is not None:
            ax_std.axhline(bf16_acc, color="#4B5563", linestyle="-", linewidth=0.9, alpha=0.5)
            ax_std.axhline(bf16_acc - 1.0, color="#B45309", linestyle="--", linewidth=1.0, label="−1 pp Budget")
            ax_std.axhline(bf16_acc - 3.0, color="#DC2626", linestyle=":", linewidth=1.0, label="−3 pp Budget")
        for arm in pareto_arms:
            adata = std_t1["arms"].get(arm)
            if not adata:
                continue
            acc = _scored_macro_acc(adata, ("gsm8k", "humaneval", "mbpp"))
            if acc is None:
                continue
            sp = 1.0 if arm == "bf16" else adata["vs_bf16"]["all"]["completion_time_speedup"]["estimate"]
            marker = "D" if arm.startswith("hier_") else ("X" if arm == "replica_dflash" else "o")
            size = 78 if arm.startswith("hier_") else 58
            ax_std.scatter([sp], [acc], color=COLORS.get(arm, "#374151"), marker=marker, s=size, zorder=4, label=ARM_LABELS.get(arm, arm))
            ax_std.annotate(
                arm.replace("direct_", "D:").replace("hier_", "H:").replace("replica_dflash", "Unchecked-4b").replace("quantspec_g8", "QS-γ8"),
                (sp, acc),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7.3,
            )
        ax_std.set_xlabel("Speedup over BF16 on Standard Suite (×)")
        ax_std.set_ylabel("Graded Accuracy: GSM8K + HumanEval + MBPP (%)")
        ax_std.set_title("Panel A: Standard Suite Graded Quality vs Speedup")

    # Panel B: OOD Graded Accuracy (SVAMP + BigCodeBench) vs Speedup
    if ood_t1:
        bf16_ood_acc = _scored_macro_acc(ood_t1["arms"]["bf16"], ("svamp", "bigcodebench")) if "bf16" in ood_t1["arms"] else None
        if bf16_ood_acc is not None:
            ax_ood.axhline(bf16_ood_acc, color="#4B5563", linestyle="-", linewidth=0.9, alpha=0.5)
            ax_ood.axhline(bf16_ood_acc - 1.0, color="#B45309", linestyle="--", linewidth=1.0, label="−1 pp Budget")
            ax_ood.axhline(bf16_ood_acc - 3.0, color="#DC2626", linestyle=":", linewidth=1.0, label="−3 pp Budget")
        for arm in pareto_arms:
            adata = ood_t1["arms"].get(arm)
            if not adata:
                continue
            acc = _scored_macro_acc(adata, ("svamp", "bigcodebench"))
            if acc is None:
                continue
            sp = 1.0 if arm == "bf16" else adata["vs_bf16"]["all"]["completion_time_speedup"]["estimate"]
            marker = "D" if arm.startswith("hier_") else ("X" if arm == "replica_dflash" else "o")
            size = 78 if arm.startswith("hier_") else 58
            ax_ood.scatter([sp], [acc], color=COLORS.get(arm, "#374151"), marker=marker, s=size, zorder=4)
            ax_ood.annotate(
                arm.replace("direct_", "D:").replace("hier_", "H:").replace("replica_dflash", "Unchecked-4b").replace("quantspec_g8", "QS-γ8"),
                (sp, acc),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7.3,
            )
        ax_ood.set_xlabel("Speedup over BF16 on Untouched OOD Suite (×)")
        ax_ood.set_ylabel("Graded Accuracy: SVAMP + BigCodeBench (%)")
        ax_ood.set_title("Panel B: OOD Suite Graded Quality vs Speedup")

    # Panel C: BF16 First-Divergence Fidelity (% <= 0.25 nat) vs Speedup
    for suite_label, suite_obj, marker_style in (
        ("Standard", std_t1, "D"),
        ("OOD", ood_t1, "s"),
    ):
        if not suite_obj:
            continue
        xs_hier, ys_hier = [], []
        xs_dir, ys_dir = [], []
        for arm in pareto_arms:
            adata = suite_obj["arms"].get(arm)
            if not adata or not adata.get("fidelity"):
                continue
            sp = 1.0 if arm == "bf16" else adata["vs_bf16"]["all"]["completion_time_speedup"]["estimate"]
            fid = adata["fidelity"]["within_025_pct"]
            ax_fid.scatter(
                [sp],
                [fid],
                color=COLORS.get(arm, "#374151"),
                marker=marker_style if not arm.startswith("hier_") else "*",
                s=85 if arm.startswith("hier_") else 52,
                alpha=0.9,
                zorder=4,
            )
            if arm in ("hier_d0", "hier_d05", "hier_d1", "replica_dflash", "quantspec_g8") and suite_label == "Standard":
                ax_fid.annotate(
                    arm.replace("hier_", "Ours ").replace("replica_dflash", "Unchecked-4b").replace("quantspec_g8", "QS-γ8"),
                    (sp, fid),
                    textcoords="offset points",
                    xytext=(4, -8 if arm == "replica_dflash" else 4),
                    fontsize=7.2,
                )
            if arm in ("hier_d0", "hier_ties", "hier_d05", "hier_d1"):
                xs_hier.append(sp)
                ys_hier.append(fid)
            elif arm in ("direct_d0", "direct_ties", "direct_d05", "direct_d1"):
                xs_dir.append(sp)
                ys_dir.append(fid)
        if xs_hier:
            ax_fid.plot(xs_hier, ys_hier, color="#059669", linestyle="-" if suite_label == "Standard" else "--", linewidth=1.6, label=f"Ours δ-curve ({suite_label})")
        if xs_dir:
            ax_fid.plot(xs_dir, ys_dir, color="#2563EB", linestyle="-" if suite_label == "Standard" else "--", linewidth=1.3, label=f"Direct δ-curve ({suite_label})")

    ax_fid.set_xlabel("Speedup over BF16 (×)")
    ax_fid.set_ylabel("Prompts Within ≤ 0.25 nat of BF16 Greedy (%)")
    ax_fid.set_title("Panel C: BF16 Logit Fidelity vs Speedup")
    ax_fid.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=7.5)

    fig.suptitle("Task Accuracy & BF16 Logit Fidelity Pareto Frontier (Qwen3-8B · NVIDIA L40S)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()

    saved = []
    for ext in ("pdf", "png"):
        p = out_dir / f"fig_quality_pareto.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def write_csv_and_markdown_tables(
    std_t1: dict | None,
    ood_t1: dict | None,
    qcal_t1: dict | None,
    std_batch: dict,
    ood_batch: dict,
    out_dir: Path,
) -> None:
    """Export structured CSVs and a comprehensive TABLES.md summary."""
    md_lines = ["# Phase 2 MLSys Consolidated Tables (Qwen3-8B · NVIDIA L40S)\n"]

    def _emit_t1(title: str, csv_name: str, suite: dict | None, datasets: tuple[str, ...], scored: tuple[str, ...]):
        if not suite:
            return
        rows_csv = []
        md_lines.append(f"## {title}\n")
        ds_headers = " | ".join(f"{d.upper()} ×" for d in datasets)
        acc_headers = " | ".join(f"{d.upper()} Acc" for d in scored)
        md_lines.append(
            f"| Arm | Method | tok/s | vs BF16 (95% CI) | vs Matched Direct (95% CI) | {ds_headers} | τ_outer / τ | TTFT (ms) | {acc_headers} | ≤0.25 nat (%) |"
        )
        sep_cols = 7 + len(datasets) + len(scored)
        md_lines.append("|" + "|".join(["---"] * sep_cols) + "|")

        for arm in TABLE1_ORDER:
            if arm not in suite["arms"]:
                continue
            ad = suite["arms"][arm]
            met = ad["metrics"]
            tok_s = met["all"]["tok_per_s"]
            ttft_ms = 1000.0 * (met["all"]["mean_ttft_s"] or 0.0)
            if arm == "bf16":
                vs_b_str = "1.000×"
                sp_b, sp_b_lo, sp_b_hi = 1.0, 1.0, 1.0
            else:
                vb = ad["vs_bf16"]["all"]["completion_time_speedup"]
                sp_b, (sp_b_lo, sp_b_hi) = vb["estimate"], vb["paired_95pct"]
                vs_b_str = f"{sp_b:.3f}× [{sp_b_lo:.3f}, {sp_b_hi:.3f}]"

            if ad["vs_matched_direct"]:
                vd = ad["vs_matched_direct"]["all"]["completion_time_speedup"]
                sp_d, (sp_d_lo, sp_d_hi) = vd["estimate"], vd["paired_95pct"]
                vs_d_str = f"**{sp_d:.3f}×** [{sp_d_lo:.3f}, {sp_d_hi:.3f}]"
            else:
                sp_d = sp_d_lo = sp_d_hi = None
                vs_d_str = "—"

            tr = ad.get("trace")
            tau_val = tr["all"]["tau_outer"] if tr and "all" in tr else met["all"].get("tau")
            tau_str = f"{tau_val:.2f}" if tau_val is not None else "—"

            ds_cells = []
            ds_dict = {}
            for d in datasets:
                if arm == "bf16":
                    ds_cells.append("1.00×")
                    ds_dict[f"{d}_speedup_vs_bf16"] = 1.0
                elif ad["vs_bf16"] and d in ad["vs_bf16"]:
                    v = ad["vs_bf16"][d]["completion_time_speedup"]["estimate"]
                    ds_cells.append(f"{v:.2f}×")
                    ds_dict[f"{d}_speedup_vs_bf16"] = v
                else:
                    ds_cells.append("—")

            acc_cells = []
            acc_dict = {}
            for d in scored:
                ac = met.get(d, {}).get("accuracy")
                if ac is not None:
                    acc_cells.append(f"{100.0 * ac:.1f}%")
                    acc_dict[f"{d}_accuracy_pct"] = 100.0 * ac
                else:
                    acc_cells.append("—")

            fid_pct = ad["fidelity"]["within_025_pct"] if ad.get("fidelity") else None
            fid_str = f"{fid_pct:.1f}%" if fid_pct is not None else "—"

            md_lines.append(
                f"| `{arm}` | {ad['label']} | {tok_s:.1f} | {vs_b_str} | {vs_d_str} | "
                + " | ".join(ds_cells)
                + f" | {tau_str} | {ttft_ms:.1f} | "
                + " | ".join(acc_cells)
                + f" | {fid_str} |"
            )
            rows_csv.append({
                "arm": arm,
                "label": ad["label"],
                "tok_per_s": round(tok_s, 3),
                "speedup_vs_bf16": round(sp_b, 4),
                "speedup_vs_bf16_ci_low": round(sp_b_lo, 4),
                "speedup_vs_bf16_ci_high": round(sp_b_hi, 4),
                "speedup_vs_matched_direct": round(sp_d, 4) if sp_d is not None else "",
                "speedup_vs_direct_ci_low": round(sp_d_lo, 4) if sp_d_lo is not None else "",
                "speedup_vs_direct_ci_high": round(sp_d_hi, 4) if sp_d_hi is not None else "",
                "tau": round(tau_val, 3) if tau_val is not None else "",
                "mean_ttft_ms": round(ttft_ms, 2),
                "within_025_nat_pct": round(fid_pct, 2) if fid_pct is not None else "",
                **{k: round(v, 4) for k, v in ds_dict.items()},
                **{k: round(v, 2) for k, v in acc_dict.items()},
            })
        md_lines.append("")

        if rows_csv:
            with (out_dir / csv_name).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
                writer.writeheader()
                writer.writerows(rows_csv)

    _emit_t1(
        "Standard Held-Out Suite (`standard_v1.jsonl`, 464 prompts, `[0% in q276]`)",
        "table_standard_12arms.csv",
        std_t1,
        ("gsm8k", "humaneval", "mbpp", "chat"),
        ("gsm8k", "humaneval", "mbpp"),
    )
    _emit_t1(
        "Untouched OOD Suite (`untouched_v1.jsonl`, 320 prompts, `[0% in q276]`)",
        "table_ood_12arms.csv",
        ood_t1,
        ("svamp", "bigcodebench", "chat", "translation"),
        ("svamp", "bigcodebench"),
    )
    _emit_t1(
        "Calibration-Included Check (`quantcal_eval128.jsonl`, 128 prompts, `[100% in q276]`)",
        "table_q276_calcheck.csv",
        qcal_t1,
        ("gsm8k", "humaneval"),
        ("gsm8k", "humaneval"),
    )

    def _emit_batch(title: str, csv_name: str, bsuite: dict):
        if not bsuite["arms"]:
            return
        md_lines.append(f"## {title}\n")
        md_lines.append(
            "| Arm | B | tok/s | vs BF16@B (95% CI) | vs Matched Direct@B (95% CI) | τ_outer / τ_direct | τ_inner | Active Lanes |"
        )
        md_lines.append("|---|---|---|---|---|---|---|---|")
        rows_csv = []
        ordered_arms = []
        for b in (1, 2, 4, 8):
            for cand in (
                f"bf16_b{b}",
                f"direct_w8_int8_d0_b{b}",
                f"r3_hier_w8_int4_d0_b{b}",
                f"direct_w8_int8_d05_b{b}",
                f"r4_hier_w8_int4_d05_b{b}",
                f"direct_w8_int8_d1_b{b}",
                f"r4_hier_w8_int4_d1_b{b}",
                f"replica_dflash_w8_int4_b{b}",
            ):
                if cand in bsuite["arms"]:
                    ordered_arms.append((cand, b))
        for anchor in ("hier_full_d0_b1", "hier_full_d05_b1", "hier_full_d1_b1"):
            if anchor in bsuite["arms"]:
                ordered_arms.append((anchor, 1))

        for arm, b in ordered_arms:
            ad = bsuite["arms"][arm]
            tok_s = ad["metrics"]["all"]["tok_per_s"]
            vb = ad.get("vs_bf16", {})
            if arm.startswith("bf16_"):
                vb_str = "1.000×"
                vb_est = 1.0
            elif vb and "all" in vb:
                vb_est = vb["all"]["estimate"]
                lo, hi = vb["all"]["ci95"]
                vb_str = f"{vb_est:.3f}× [{lo:.3f}, {hi:.3f}]"
            else:
                vb_est = None
                vb_str = "—"

            vd = ad.get("vs_matched_direct", {})
            if vd and "all" in vd:
                vd_est = vd["all"]["estimate"]
                lo, hi = vd["all"]["ci95"]
                vd_str = f"**{vd_est:.3f}×** [{lo:.3f}, {hi:.3f}]"
            else:
                vd_est = None
                vd_str = "—"

            tr = (ad.get("trace") or {}).get("all") or {}
            tau_o = tr.get("tau_outer") if tr else ad["metrics"]["all"].get("tau")
            tau_i = tr.get("tau_inner")
            lanes = tr.get("mean_active_lanes")

            md_lines.append(
                f"| `{arm}` | {b} | {tok_s:.1f} | {vb_str} | {vd_str} | "
                f"{f'{tau_o:.2f}' if tau_o is not None else '—'} | "
                f"{f'{tau_i:.2f}' if tau_i is not None else '—'} | "
                f"{f'{lanes:.2f}' if lanes is not None else '—'} |"
            )
            rows_csv.append({
                "arm": arm,
                "batch_size": b,
                "tok_per_s": round(tok_s, 3),
                "speedup_vs_bf16": round(vb_est, 4) if vb_est is not None else "",
                "speedup_vs_matched_direct": round(vd_est, 4) if vd_est is not None else "",
                "tau_outer_or_direct": round(tau_o, 3) if tau_o is not None else "",
                "tau_inner": round(tau_i, 3) if tau_i is not None else "",
                "mean_active_lanes": round(lanes, 3) if lanes is not None else "",
            })
        md_lines.append("")
        if rows_csv:
            with (out_dir / csv_name).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
                writer.writeheader()
                writer.writerows(rows_csv)

    _emit_batch(
        "Standard Suite Batch Scaling (`BSZ = 1, 2, 4, 8`, 256 prompts)",
        "table_bsz_standard.csv",
        std_batch,
    )
    _emit_batch(
        "Untouched OOD Suite Batch Scaling (`BSZ = 1, 2, 4, 8`, 192 prompts)",
        "table_bsz_ood.csv",
        ood_batch,
    )

    (out_dir / "TABLES.md").write_text("\n".join(md_lines))


def run_all(
    *,
    results_root: Path = RESULTS_ROOT,
    out_dir: Path = DEFAULT_OUT,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    std_t1_dir = results_root / "exp2_std_table1"
    ood_t1_dir = results_root / "exp2_table1"
    ood_top_dir = results_root / "exp2_ood_topup"
    qcal_dir = results_root / "exp2_q276_calcheck"

    std_t1 = consolidate_table1_suite(std_t1_dir) if (std_t1_dir / "summary.json").exists() else None
    ood_t1 = (
        consolidate_table1_suite(ood_t1_dir, ood_top_dir if (ood_top_dir / "summary.json").exists() else None)
        if (ood_t1_dir / "summary.json").exists()
        else None
    )
    qcal_t1 = consolidate_table1_suite(qcal_dir) if (qcal_dir / "summary.json").exists() else None

    std_batch = consolidate_batch_suite([
        results_root / "exp2_std_batch1248",
        results_root / "exp2_std_batch1248_d0",
        results_root / "exp2_std_batch1248_lossy",
    ])
    ood_batch = consolidate_batch_suite([
        results_root / "exp2_table2_batch",
        results_root / "exp2_ood_batch8_lossy",
    ])

    figs = []
    figs.extend(plot_bsz_scaling(std_batch, ood_batch, out_dir))
    figs.extend(plot_multibench_baselines(std_t1, ood_t1, qcal_t1, out_dir))
    figs.extend(plot_quality_pareto(std_t1, ood_t1, out_dir))

    write_csv_and_markdown_tables(std_t1, ood_t1, qcal_t1, std_batch, ood_batch, out_dir)

    consolidated = {
        "standard_table1": std_t1,
        "ood_table1": ood_t1,
        "q276_calcheck": qcal_t1,
        "standard_batch": std_batch,
        "ood_batch": ood_batch,
        "figures": [str(p) for p in figs],
    }
    (out_dir / "mlsys_summary.json").write_text(json.dumps(consolidated, indent=2))
    return consolidated


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--grade-run", type=Path, help="Optional run dir to grade code completions on Modal CPU")
    parser.add_argument("--manifest", type=Path, help="Manifest path when using --grade-run")
    parser.add_argument("--modal-profile", default=None)
    args = parser.parse_args(argv)

    if args.grade_run is not None:
        if args.manifest is None:
            raise ValueError("--grade-run requires --manifest")
        res = grade_run_code_tasks(
            args.grade_run,
            args.manifest,
            modal_profile=args.modal_profile,
        )
        print(json.dumps(res, indent=2))
        return

    res = run_all(results_root=args.results_root, out_dir=args.out)
    print(f"Wrote {len(res['figures'])} figures + tables -> {args.out}")


if __name__ == "__main__":
    main()
