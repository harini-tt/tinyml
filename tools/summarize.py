"""Build every result table from downloaded run directories.

    python tools/summarize.py [OUT_DIR]        # default: experiments/tables

Every number is recomputed from <results>/<run>/records.jsonl, where <results> is
.results/ in the repository (tools/sync.sh downloads runs there from the Modal Volume) or
the directory named by HC_RESULTS. tokens/s = total completion tokens / total latency over
all prompts and repetitions. Writes one JSON file per table as {rows, meta}; tools/paper.py
turns them into the tables of the results page.
"""
import collections
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = Path(os.environ.get("HC_RESULTS", ROOT / ".results"))
TABLES = ROOT / "experiments" / "tables"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else TABLES
_cache = {}


# The first prompt of a run can pay a server cold start even after a warm-up pass (4 to
# 11 times slower per token for plain BF16 on the L40S, A10G and A100; a single 7-second
# request in the one-server runs). It is the same prompt in every run of a prompt set, so
# it is left out of every speed number, for every method.
COLD_START = {"gsm8k/0daf43cfc24208b1", "chat/81"}
# Accuracy and output identity are counted on the held-out prompts, which are untouched.


def records(run):
    if run not in _cache:
        rows = []
        path = S / run / "records.jsonl"
        if not path.exists():
            path = S / "part" / run / "records.jsonl"  # Rows of a job that is still running.
        if path.exists():
            for line in path.open():
                r = json.loads(line)
                # Runs from before the exactness change recorded near-tie mismatches as errors.
                if r["status"] == "error" and "Exact-mode token IDs differ" in (r.get("error") or ""):
                    r["status"] = "ok"
                if r["prompt_id"] in COLD_START:
                    continue
                rows.append(r)
        _cache[run] = rows
    return _cache[run]


def select(run, mode, head=None, replica=None, block=None, cap=None, delta=0.0, dataset=None):
    out = []
    for r in records(run):
        e, s = r["trial"]["experiment"], r["trial"]["schedule"]
        if e["mode"] != mode or r["status"] != "ok" or not r.get("completion_tokens"):
            continue
        if head is not None and e["head_precision"] != head:
            continue
        if replica is not None and e["replica_precision"] != replica:
            continue
        if block is not None and s["block_size"] != block:
            continue
        if cap is not None and s["buffer_cap"] != cap:
            continue
        if mode != "bf16_ar" and abs(e["delta"] - delta) > 1e-9:
            continue
        if dataset is not None and r["dataset"] != dataset:
            continue
        out.append(r)
    return out


def speed(rows):
    if not rows:
        return None
    return sum(r["completion_tokens"] for r in rows) / sum(r["latency_s"] for r in rows)


METHODS = {
    "bf16": "Plain BF16",
    "quantspec": "Replica drafts for BF16 (QuantSpec-style)",
    "dflash": "DFlash onto BF16",
    "dflash_relaxed": "DFlash onto BF16, relaxed check",
    "hier_exact": "Hierarchical, exact check",
    "hier_one": "Hierarchical in one server, exact check",
    "hier_relaxed": "Hierarchical, relaxed check",
    "hier_one_relaxed": "Hierarchical in one server, relaxed check",
    "replica_dflash": "DFlash onto replica, no BF16 check",
}
ORDER = list(METHODS)

# setup -> (baseline run holding the BF16 and DFlash rows, every run to search).
# For each method the fastest configuration found in those runs is reported; all of them
# were measured on the same 32 calibration prompts, which is what calibration is for.
SETUPS = {
    "B200 · Qwen3-32B": ("direct_32b_cal", ["direct_32b_cal", "replica_baselines_32b_cal", "hier_bf16head_32b_cal",
                                            "hc1_inner_sync", "hc1_delta", "hc2_bigcap", "hc4_a16_32b", "hc5_a16",
                                            "hc5_w4a4", "m1_passthrough"]),
    "H200 · Qwen3-32B": ("h200_direct", ["h200_direct", "h200_hier"]),
    "B200 · Qwen3-8B": ("bf16_cal", ["bf16_cal", "direct_bf16_cal", "direct_nvfp4_cal", "replica_baselines_cal2",
                                     "hier_bf16head_cal2", "m8_direct", "mix8_a16"]),
    "H200 · Qwen3-8B": ("h200_8b", ["h200_8b"]),
    "H100 · Qwen3-8B": ("h100_8b", ["h100_8b"]),
    "A100-80GB · Qwen3-8B": ("a100_8b", ["a100_8b"]),
    "L40S · Qwen3-8B": ("l40s_8b", ["l40s_8b"]),
    "L40S · Qwen3-4B": ("l40s_4b_direct", ["l40s_4b_direct", "l40s_4b_hier"]),
    "A10G · Qwen3-4B": ("a10_4b_direct", ["a10_4b_direct", "a10_4b_hier"]),
    "L4 · Qwen3-4B": ("l4_4b_direct", ["l4_4b_direct", "l4_4b_hier2"]),
}
SLUG = {"B200 · Qwen3-32B": "b200-32b", "H200 · Qwen3-32B": "h200-32b", "B200 · Qwen3-8B": "b200-8b",
        "H200 · Qwen3-8B": "h200-8b", "H100 · Qwen3-8B": "h100-8b", "A100-80GB · Qwen3-8B": "a100-8b",
        "L40S · Qwen3-8B": "l40s-8b", "L40S · Qwen3-4B": "l40s-4b", "A10G · Qwen3-4B": "a10g-4b",
        "L4 · Qwen3-4B": "l4-4b"}
MODE_OF = {"quantspec": "replica_to_target", "dflash": "direct", "hier_exact": "hierarchical",
           "hier_relaxed": "hierarchical", "replica_dflash": "head_to_replica"}

# Runs of the plugin (sglang_plugin/): one server holds the drafter, the replica and BF16.
# They are recorded under the mode of the server they replace, so they are listed here
# by hand: setup -> method -> runs. The plugin's settings are read from each run's metadata.
PLUGIN_RUNS = {
    "B200 · Qwen3-8B": {"hier_one": ["hier8_k32_try1"]},
    "B200 · Qwen3-32B": {"hier_one": ["hier32_k32", "hier32_k64", "hier32_a16_k64", "hier32_k96", "hier32_a16_k96",
                                      "hier32_a16_k64_pg", "hier32_a16_k64_m0.5", "hier32_k64_m0.5", "hier32_k64_m1",
                                      "hier32_mix_notdown_k64"],
                         "hier_one_relaxed": ["hier32_k64_d1", "hier32_k128_d1", "hier32_k128_d1_pg"],
                         "dflash_relaxed": ["relaxed32_d1.0"]},
    "L40S · Qwen3-8B": {"hier_one": ["hierL_k32", "hierL_k64", "hierL_k96", "hierL_k32_pg", "hierL_k64_pg",
                                     "hierL_k64_m0.5", "hierL_k32_ref", "hierL_k48_ref", "hierL_k32_m0.5_ref"],
                        "hier_one_relaxed": ["hierL_k64_d1"],
                        "dflash_relaxed": ["relaxedL_d1.0b"]},
}
PLUGIN_MODE = {"hier_one": "head_to_replica", "hier_one_relaxed": "head_to_replica", "dflash_relaxed": "direct"}


def plugin_candidates(run, key):
    path = S / run / "metadata.json"
    if not path.exists():
        return []
    env = json.loads(path.read_text())["study"].get("sglang", {}).get("extra_env", {})
    replica, _ = run_notes(run)
    groups = collections.defaultdict(list)
    for r in records(run):
        e = r["trial"]["experiment"]
        if e["mode"] == PLUGIN_MODE[key] and r["status"] == "ok" and r.get("completion_tokens"):
            groups[(e["head_precision"], r["trial"]["schedule"]["block_size"])].append(r)
    out = []
    for (head, block), rows in groups.items():
        parts = [] if key == "dflash_relaxed" else [replica, f"buffer {env.get('TINYML_HIER_BUFFER', '?')}"]
        parts.append(f"{'NVFP4' if head == 'nvfp4' else 'BF16'} drafter, block {block}")
        if float(env.get("TINYML_HIER_DELTA", 0) or 0):
            parts.append(f"delta {float(env['TINYML_HIER_DELTA']):g}")
        if float(env.get("TINYML_HIER_MARGIN", 0) or 0):
            parts.append(f"early verification below a {float(env['TINYML_HIER_MARGIN']):g} gap")
        out.append((speed(rows), ", ".join(parts)))
    return out


def run_notes(run):
    """Replica format and non-default server flags, read from the run's own metadata."""
    path = S / run / "metadata.json"
    if not path.exists():
        return "", ""
    sg = json.loads(path.read_text())["study"].get("sglang", {})
    args = sg.get("extra_args", {})
    replica = "weight-only replica" if sg.get("nvfp4_activations") == "bf16" else "4-bit-activation replica"
    if "marlin" in args.get("replica", []):
        replica += " (Marlin)"
    flags = "synchronous inner server" if "--disable-overlap-schedule" in args.get("inner", []) else ""
    return replica, flags


def candidates(run, key):
    """(tokens/s, config text) for every configuration of a method found in one run."""
    groups = collections.defaultdict(list)
    for r in records(run):
        e, sch = r["trial"]["experiment"], r["trial"]["schedule"]
        if e["mode"] != MODE_OF[key] or r["status"] != "ok" or not r.get("completion_tokens"):
            continue
        if key == "hier_exact" and e["delta"] != 0:
            continue
        if key == "hier_relaxed" and e["delta"] == 0:
            continue
        groups[(e["head_precision"], sch["block_size"], sch["buffer_cap"], e["delta"])].append(r)
    replica, flags = run_notes(run)
    out = []
    for (head, block, cap, delta), rows in groups.items():
        parts = []
        if key != "dflash" and replica:
            parts.append(replica)
        if head:
            parts.append(f"{'NVFP4' if head == 'nvfp4' else 'BF16'} drafter, block {block}")
        if key in ("quantspec", "hier_exact", "hier_relaxed"):
            parts.append(f"buffer {cap}")
        if delta:
            parts.append(f"delta {delta:g}")
        if flags and key.startswith("hier"):
            parts.append(flags)
        out.append((speed(rows), ", ".join(parts)))
    return out


# The same scheme inside one server (SGLang's stock two-model mode, BF16 verifying a
# replica that drafts N tokens); these runs record it under the bf16_ar mode.
IN_SERVER_QUANTSPEC = {
    "B200 · Qwen3-32B": [("qs32_g4", 4), ("qs32_g8", 8), ("qs32_g16", 16)],
    "L40S · Qwen3-8B": [("qsL_g4", 4), ("qsL_g8", 8)],
}


def headline():
    rows = []
    for setup, (baseline, runs) in SETUPS.items():
        base = speed(select(baseline, mode="bf16_ar"))
        if not base:
            continue
        found = {"bf16": (base, base, baseline, "greedy decoding")}
        for key in ORDER[1:]:
            best = None
            for run in runs if key in MODE_OF else []:
                local = speed(select(run, mode="bf16_ar")) or base
                for value, config in candidates(run, key):
                    if best is None or value / local > best[0] / best[1]:
                        best = (value, local, run, config)
            for run in PLUGIN_RUNS.get(setup, {}).get(key, []):
                local = speed(select(run, mode="bf16_ar"))
                if local is None and not setup.startswith("B200"):
                    # GPUs of this type differ by up to 13% in BF16 speed, so a run
                    # without its own BF16 baseline cannot be compared with another job.
                    continue
                for value, config in plugin_candidates(run, key):
                    if best is None or value / (local or base) > best[0] / best[1]:
                        best = (value, local or base, run, config)
            if key == "quantspec":
                for run, steps in IN_SERVER_QUANTSPEC.get(setup, []):
                    value = speed(select(run, mode="bf16_ar"))
                    if value and (best is None or value > best[0]):
                        best = (value, base, run, f"inside one server, {steps} draft steps")
            if best:
                found[key] = best
        # Every "vs DFlash" compares speedups over each run's own BF16, so rows measured
        # on different GPUs of the same type stay comparable.
        dflash = found["dflash"][0] / found["dflash"][1] if "dflash" in found else None
        # Relaxed DFlash as a speedup over the BF16 run in its own container, so that it
        # can be compared with rows measured on another GPU of the same type.
        relaxed = found["dflash_relaxed"][0] / found["dflash_relaxed"][1] if "dflash_relaxed" in found else None
        for key in ORDER:
            if key not in found:
                continue
            value, local, run, config = found[key]
            like = relaxed if key in ("hier_relaxed", "hier_one_relaxed") and "delta 1" in config else None
            rows.append({
                "x_dflash_relaxed": round((value / local) / like, 2) if like else None,
                "id": f"{SLUG[setup]}.{key}", "setup": setup, "method": METHODS[key], "method_key": key,
                "tok_s": round(value, 1), "x_bf16": round(value / local, 2),
                "x_dflash": round((value / local) / dflash, 2) if dflash and key != "bf16" else None,
                "config": config, "run": run,
            })
    return rows


def accuracy():
    rows = []
    run = "hc2_eval"
    base = {r["prompt_id"]: r for r in select(run, mode="bf16_ar") if r["dataset"] == "gsm8k"}
    if not base:
        return rows

    grades = collections.defaultdict(dict)  # experiment id -> task -> passed (isolated execution)
    path = TABLES / "humaneval_grades.jsonl"  # From scripts/modal_b200.py::grade_humaneval.
    if path.exists():
        for line in path.open():
            g_row = json.loads(line)
            grades[g_row["experiment_id"]][g_row["task_id"]] = bool(g_row["passed"])

    def add(label, key, rs, run_name, config):
        g = {r["prompt_id"]: r for r in rs if r["dataset"] == "gsm8k"}
        if not g:
            return
        correct = sum(bool(r["correct"]) for r in g.values())
        he = grades.get(rs[0]["experiment_id"], {})
        rows.append({
            "humaneval_passed": sum(he.values()) if he else None,
            "humaneval_total": len(he) if he else None,
            "id": key, "method": label, "correct": correct, "total": len(g),
            "accuracy_pct": round(100 * correct / len(g), 1),
            "vs_bf16_prompts": correct - sum(bool(base[p]["correct"]) for p in g if p in base),
            "tok_s": round(speed(rs), 0), "config": config, "run": run_name,
        })

    add("Plain BF16", "bf16", select(run, mode="bf16_ar"), run, "greedy")
    for delta in (0.0, 0.25, 0.5, 1.0):
        label = "Hierarchical, exact check" if delta == 0 else f"Hierarchical, relaxed (delta {delta:g})"
        add(label, f"hier-{delta:g}", select(run, mode="hierarchical", delta=delta), run, "block 16, buffer 64")
    add("DFlash onto replica, no BF16 check", "replica-dflash",
        select("hc3_replica_eval", mode="head_to_replica"), "hc3_replica_eval", "block 16")
    add("Replica alone, no BF16 check", "replica-ar",
        select("hc3_replica_eval", mode="replica_ar"), "hc3_replica_eval", "greedy")
    same = identity()
    for row in rows:
        row.update({"identical": None, "identical_total": None, "near_tie": None, "over_1_nat": None,
                    "max_gap_nats": None})
        row.update(same.get(row["id"], {}))
    if same.get("bf16"):
        # The first row is the reference itself; show the second BF16 launch against it.
        rows[0].update(same["bf16"])
    return rows


REGIME_RUNS = {
    "B200 · Qwen3-32B": ("regime32_direct", "regime32_hier", "regime32_replica"),
    "L40S · Qwen3-8B": ("regimeL_direct", "regimeL_hier", "regimeL_replica"),
}
# Further hierarchical runs on the same prompts (adaptive buffer), and relaxed DFlash.
REGIME_MORE = {"B200 · Qwen3-32B": ["adapt32_regime"], "L40S · Qwen3-8B": ["adaptL_regime"]}
REGIME_RELAXED_DFLASH = {"B200 · Qwen3-32B": "regime32_relaxed", "L40S · Qwen3-8B": "regimeL_relaxed"}
REGIME_DATASETS = ("chat", "translation", "summarization", "qa", "rag", "longform")
REGIME_NAMES = {"chat": "Chat (MT-Bench)", "translation": "Translation", "summarization": "Summarization",
                "qa": "Question answering", "rag": "Retrieval-augmented", "longform": "Long-form writing"}


def regime():
    rows = []
    for setup, (direct_run, hier_run, replica_run) in REGIME_RUNS.items():
        for ds in REGIME_DATASETS:
            bf16 = speed(select(direct_run, mode="bf16_ar", dataset=ds))
            dflash = max((speed(select(direct_run, mode="direct", head=h, block=16, dataset=ds)) or 0)
                         for h in ("bf16", "nvfp4")) or None
            if not bf16 or not dflash:
                continue
            def best(delta):
                """Fastest hierarchical configuration, as a speedup over that job's own BF16."""
                found = []
                for run in [hier_run] + REGIME_MORE.get(setup, []):
                    local = speed(select(run, mode="bf16_ar", dataset=ds)) or bf16
                    for cap in (16, 32, 64, 128):
                        rs = select(run, mode="hierarchical", cap=cap, delta=delta, dataset=ds)
                        if len(rs) >= 15:
                            found.append((speed(rs) / local, speed(rs)))
                return max(found, default=(None, None))

            exact, relaxed = best(0.0), best(1.0)
            caps = sorted({r["trial"]["schedule"]["buffer_cap"]
                           for r in select(hier_run, mode="hierarchical", delta=0.0, dataset=ds)})
            agree = select(hier_run, mode="hierarchical", cap=caps[0], delta=0.0, dataset=ds) if caps else []
            accepted = sum(r["counters"]["bf16_verification_accepted"] for r in agree)
            rejected = sum(r["counters"]["bf16_verification_rejections"] for r in agree)
            rd_run = REGIME_RELAXED_DFLASH.get(setup)
            rd = max((speed(select(rd_run, mode="direct", head=h, block=16, dataset=ds)) or 0)
                     for h in ("bf16", "nvfp4")) if rd_run else 0
            rd_x = rd / (speed(select(rd_run, mode="bf16_ar", dataset=ds)) or bf16) if rd else None
            lengths = [r["completion_tokens"] for r in select(direct_run, mode="bf16_ar", dataset=ds)]
            d = select(direct_run, mode="direct", head="bf16", block=16, dataset=ds)
            calls = sum(r["counters"].get("bf16_verification_calls", 0) for r in d)
            # Compare speedups over each job's own BF16 run (different GPUs of the same type).
            x_dflash = dflash / bf16
            rows.append({
                "id": f"{SLUG[setup]}.{ds}", "setup": setup, "dataset": REGIME_NAMES[ds],
                "avg_output_tokens": round(sum(lengths) / len(lengths)) if lengths else None,
                "drafter_tokens_per_round": round(sum(r["completion_tokens"] for r in d) / calls, 2) if calls else None,
                "bf16_tok_s": round(bf16, 1), "dflash_tok_s": round(dflash, 1),
                "dflash_x_bf16": round(x_dflash, 2),
                "agreement_pct": round(100 * accepted / (accepted + rejected), 1) if accepted else None,
                "hier_exact_tok_s": round(exact[1], 1) if exact[0] else None,
                "hier_exact_x_dflash": round(exact[0] / x_dflash, 2) if exact[0] else None,
                "hier_relaxed_tok_s": round(relaxed[1], 1) if relaxed[0] else None,
                "hier_relaxed_x_dflash": round(relaxed[0] / x_dflash, 2) if relaxed[0] else None,
                "dflash_relaxed_x_dflash": round(rd_x / x_dflash, 2) if rd_x else None,
                "hier_relaxed_x_dflash_relaxed": round(relaxed[0] / rd_x, 2) if relaxed[0] and rd_x else None,
                "run": f"{direct_run}, {hier_run}",
            })
    return rows


WHY = [  # setup, run with BF16 + DFlash rows, run with hierarchical rows, replica label
    ("B200 · Qwen3-32B", "direct_32b_cal", "hier_bf16head_32b_cal", "4-bit activations"),
    ("B200 · Qwen3-32B", "direct_32b_cal", "hc4_a16_32b", "weight-only"),
    ("H200 · Qwen3-32B", "h200_direct", "h200_hier", "weight-only (Marlin)"),
    ("B200 · Qwen3-8B", "m8_direct", "hier_bf16head_cal2", "4-bit activations"),
    ("B200 · Qwen3-8B", "m8_direct", "mix8_a16", "weight-only"),
    ("H200 · Qwen3-8B", "h200_8b", "h200_8b", "weight-only (Marlin)"),
    ("H100 · Qwen3-8B", "h100_8b", "h100_8b", "weight-only (Marlin)"),
    ("A100-80GB · Qwen3-8B", "a100_8b", "a100_8b", "weight-only (Marlin)"),
    ("L40S · Qwen3-8B", "l40s_8b", "l40s_8b", "weight-only (Marlin)"),
]


def why():
    """Per setup: the two quantities that decide the outcome, both with the BF16 drafter.

    round ratio = one DFlash round verified by BF16 / one verified by the replica (the
    replica round is the slope of buffer-fill time against inner rounds across buffer
    sizes); agreement = share of replica tokens BF16 accepts at the exact check.
    """
    rows = []
    for setup, drun, hrun, replica in WHY:
        bf = select(drun, mode="bf16_ar")
        d = select(drun, mode="direct", head="bf16", block=16)
        h = select(hrun, mode="hierarchical", block=16, delta=0.0)
        if not (bf and d and h):
            continue
        step = 1000 * sum(r["latency_s"] for r in bf) / sum(r["completion_tokens"] for r in bf)
        calls = sum(r["counters"]["bf16_verification_calls"] for r in d)
        bf16_round = 1000 * sum(r["latency_s"] for r in d) / calls
        base_d = speed(bf)
        base_h = speed(select(hrun, mode="bf16_ar")) or base_d
        points, best, accepted, rejected = [], 0.0, 0, 0
        for cap in sorted({r["trial"]["schedule"]["buffer_cap"] for r in h}):
            rs = [r for r in h if r["trial"]["schedule"]["buffer_cap"] == cap]
            n = sum(r["counters"]["bf16_verification_calls"] for r in rs)
            points.append((sum(r["counters"]["inner_rounds"] for r in rs) / n,
                           1000 * sum(r["stage_seconds"]["buffer_fill"] for r in rs) / n))
            best = max(best, speed(rs) / base_h)
            accepted += sum(r["counters"]["bf16_verification_accepted"] for r in rs)
            rejected += sum(r["counters"]["bf16_verification_rejections"] for r in rs)
        if len(points) > 1:
            mx = sum(x for x, _ in points) / len(points)
            my = sum(y for _, y in points) / len(points)
            replica_round = sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x, _ in points)
        else:
            replica_round = points[0][1] / points[0][0]
        rows.append({
            "id": f"{SLUG[setup]}.{'a4' if replica.startswith('4-bit') else 'a16'}",
            "setup": setup, "replica": replica,
            "bf16_step_ms": round(step, 1), "bf16_round_ms": round(bf16_round, 1),
            "replica_round_ms": round(replica_round, 1),
            "round_ratio": round(bf16_round / replica_round, 2),
            "agreement_pct": round(100 * accepted / (accepted + rejected), 1),
            "hier_exact_x_dflash": round(best / (speed(d) / base_d), 2),
            "run": f"{drun}, {hrun}" if drun != hrun else drun,
        })
    return rows


def identity():
    """Held-out outputs that equal the BF16 run's token for token (first repetition)."""
    ref = {}
    for r in select("hc2_eval", mode="bf16_ar"):
        ref.setdefault(r["prompt_id"], r["token_ids"])
    div_path = TABLES / "divergence_heldout_32b.json"  # From sglang_engine.divergence.
    gaps = collections.defaultdict(list)  # experiment id -> BF16 logprob gap at each first difference
    if div_path.exists():
        for entry in json.loads(div_path.read_text())["prompts"]:
            if "gap" in entry:
                gaps[entry["experiment_id"]].append(entry["gap"])

    def count(rs):
        seen = {}
        for r in rs:
            if r["prompt_id"] in ref:
                seen.setdefault(r["prompt_id"], r["token_ids"])
        if not seen:
            return {}
        g = gaps.get(rs[0]["experiment_id"])
        return {"identical": sum(seen[p] == ref[p] for p in seen), "identical_total": len(seen),
                # Of the outputs that differ: how far below BF16's best its first different token scored.
                "near_tie": sum(x <= 0.2501 for x in g) if g else None,
                "over_1_nat": sum(x > 1.0 + 1e-4 for x in g) if g else None,
                "max_gap_nats": round(max(g), 2) if g else None}

    return {
        "bf16": count(select("bf16_eval_again", mode="bf16_ar")),
        **{f"hier-{d:g}": count(select("hc2_eval", mode="hierarchical", delta=d)) for d in (0.0, 0.25, 0.5, 1.0)},
        "replica-dflash": count(select("hc3_replica_eval", mode="head_to_replica")),
        "replica-ar": count(select("hc3_replica_eval", mode="replica_ar")),
    }


def bybench():
    """Measured speed per benchmark (no fit): each method as a speedup over the BF16 run
    of the same prompts in its own job."""
    spec = [  # setup, check, (DFlash run, select kwargs, BF16 run), (ours run, select kwargs)
        ("L40S · Qwen3-8B", "Exact", ("l40s_8b", dict(mode="direct", block=16), "l40s_8b"),
         ("l40s_8b", dict(mode="hierarchical", cap=64, delta=0.0))),
        ("L40S · Qwen3-8B", "Relaxed, delta 1.0", ("relaxedL_d1.0b", dict(mode="direct", block=16), "relaxedL_d1.0b"),
         ("l40s_8b", dict(mode="hierarchical", cap=64, delta=1.0))),
        ("B200 · Qwen3-32B", "Relaxed, delta 1.0", ("relaxed32_d1.0", dict(mode="direct", head="nvfp4", block=16), "direct_32b_cal"),
         ("hc5_w4a4", dict(mode="hierarchical", head="nvfp4", cap=128, delta=1.0))),
    ]
    rows = []
    for setup, check, (drun, dsel, dbase), (orun, osel) in spec:
        for ds, name in (("gsm8k", "GSM8K"), ("humaneval", "HumanEval")):
            d, o = select(drun, dataset=ds, **dsel), select(orun, dataset=ds, **osel)
            db, ob = select(dbase, mode="bf16_ar", dataset=ds), select(orun, mode="bf16_ar", dataset=ds)
            if not (d and o and db and ob):
                continue
            dx, ox = speed(d) / speed(db), speed(o) / speed(ob)
            rows.append({
                "id": f"{SLUG[setup]}.{check}.{ds}", "setup": setup, "check": check, "benchmark": name,
                "avg_output_tokens": round(sum(r["completion_tokens"] for r in o) / len(o)),
                "dflash_x": round(dx, 2), "ours_x": round(ox, 2), "ours_tok_s": round(speed(o), 1),
                "ours_vs_dflash": round(ox / dx, 2), "run": f"{orun}, {drun}",
            })
    return rows


META = [
    {"label": "Built by", "value": "tools/summarize.py from runs/*/records.jsonl on the Modal Volume"},
    {"label": "Tokens per second", "value": "total completion tokens / total latency over all prompts and repetitions"},
]
OUT.mkdir(parents=True, exist_ok=True)
def extras():
    """Single numbers the paper tables need that are not a 'best of' row."""
    two = select("hier_bf16head_cal2", mode="hierarchical", head="bf16", block=16, cap=32, delta=0.0)
    base = speed(select("hier_bf16head_cal2", mode="bf16_ar")) or speed(select("bf16_cal", mode="bf16_ar"))
    return [{"id": "b200-8b.two_servers_w4a4_k32", "tok_s": round(speed(two), 1) if two else None,
             "x_bf16": round(speed(two) / base, 2) if two and base else None, "run": "hier_bf16head_cal2"}]


# --- Held-out speed -----------------------------------------------------------------
# The replica is quantized (GPTQ) on BF16's own outputs for the calibration prompts, so
# BF16 agrees with it more often on those prompts than on new ones: the same-machine
# L40S comparison gives 1.31x on the 31 calibration prompts and 1.09x on 255 held-out
# ones. Speeds to quote are the held-out ones below; calibration-prompt speeds are for
# tuning.
EVAL_COLD_START = "gsm8k/75188122e96b5843"  # First evaluation prompt; see COLD_START.

# (id, setup, rule, engine, ours, DFlash). Each side is (run, select kwargs, run whose
# BF16 rows normalize it or None when both sides ran in one job).
HELDOUT = [
    ("l40s-8b.exact.one", "L40S · Qwen3-8B", "Exact", "one server",
     ("evalL_pair", dict(mode="head_to_replica"), None), ("evalL_pair", dict(mode="direct", block=16), None)),
    ("l40s-8b.exact.one-q276", "L40S · Qwen3-8B", "Exact", "one server, replica quantized on 276 other prompts",
     ("evalL_pair_q276", dict(mode="head_to_replica"), None), ("evalL_pair_q276", dict(mode="direct", block=16), None)),
    ("l40s-8b.exact.one-q1k", "L40S · Qwen3-8B", "Exact", "one server, replica quantized on 1,044 other prompts",
     ("evalL_pair_q1k", dict(mode="head_to_replica"), None), ("evalL_pair_q1k", dict(mode="direct", block=16), None)),
    ("l40s-8b.relaxed.one-q276", "L40S · Qwen3-8B", "Relaxed, delta 1.0", "one server, replica quantized on 276 other prompts",
     ("evalL_relaxed_pair", dict(mode="head_to_replica"), None), ("evalL_relaxed_pair", dict(mode="direct", block=16), None)),
    ("l40s-8b.exact.one-early", "L40S · Qwen3-8B", "Exact", "one server, early verification",
     ("evalL_one", dict(mode="head_to_replica"), "evalL_one"), ("evalL_main2", dict(mode="direct", block=16), "evalL_main2")),
    ("l40s-8b.exact.two", "L40S · Qwen3-8B", "Exact", "two servers",
     ("evalL_main2", dict(mode="hierarchical", cap=64, delta=0.0), None), ("evalL_main2", dict(mode="direct", block=16), None)),
    ("l40s-8b.relaxed.two", "L40S · Qwen3-8B", "Relaxed, delta 1.0", "two servers",
     ("evalL_main2", dict(mode="hierarchical", cap=64, delta=1.0), "evalL_main2"),
     ("evalL_relaxed2", dict(mode="direct", block=16), "evalL_relaxed2")),
    ("l40s-8b.relaxed.one", "L40S · Qwen3-8B", "Relaxed, delta 1.0", "one server",
     ("evalL_one_relaxed", dict(mode="head_to_replica"), "evalL_one_relaxed"),
     ("evalL_relaxed2", dict(mode="direct", block=16), "evalL_relaxed2")),
    ("a10g-4b.exact.one", "A10G · Qwen3-4B", "Exact", "one server",
     ("eval4_a10", dict(mode="head_to_replica"), None), ("eval4_a10", dict(mode="direct", block=16), None)),
    ("b200-32b.exact.two-a4", "B200 · Qwen3-32B", "Exact", "two servers, 4-bit-activation replica",
     ("eval32_hier", dict(mode="hierarchical", cap=64, delta=0.0), "eval32_hier"),
     ("eval32_direct", dict(mode="direct", block=16), "eval32_direct")),
    ("b200-32b.exact.two-a16", "B200 · Qwen3-32B", "Exact", "two servers, weight-only replica",
     ("eval32_a16", dict(mode="hierarchical", cap=96, delta=0.0), "eval32_a16"),
     ("eval32_direct", dict(mode="direct", block=16), "eval32_direct")),
    ("b200-32b.exact.one", "B200 · Qwen3-32B", "Exact", "one server, weight-only replica",
     ("eval32_one", dict(mode="head_to_replica"), "eval32_direct"),
     ("eval32_direct", dict(mode="direct", block=16), "eval32_direct")),
    ("b200-32b.relaxed.two", "B200 · Qwen3-32B", "Relaxed, delta 1.0", "two servers",
     ("eval32_hier", dict(mode="hierarchical", cap=128, delta=1.0), "eval32_hier"),
     ("eval32_relaxed", dict(mode="direct", block=16), "eval32_direct")),
]


def heldout():
    import random

    def side(spec):
        run, kwargs, base_run = spec
        rows = {r["prompt_id"]: r for r in select(run, **kwargs) if r["prompt_id"] != EVAL_COLD_START}
        base = None
        if base_run:
            base = {r["prompt_id"]: r for r in select(base_run, mode="bf16_ar") if r["prompt_id"] != EVAL_COLD_START}
        return rows, base

    def normalized(rows, base, pick):
        value = speed([rows[i] for i in pick])
        return value / speed([base[i] for i in pick]) if base else value

    out = []
    for key, setup, rule, engine, ours_spec, dflash_spec in HELDOUT:
        (ours, ours_base), (dflash, dflash_base) = side(ours_spec), side(dflash_spec)
        ids = set(ours) & set(dflash)
        for base in (ours_base, dflash_base):
            if base is not None:
                ids &= set(base)
        ids = sorted(ids)
        if len(ids) < 64:
            continue
        ratio = lambda pick: normalized(ours, ours_base, pick) / normalized(dflash, dflash_base, pick)  # noqa: E731
        rng = random.Random(0)
        boot = sorted(ratio([rng.choice(ids) for _ in ids]) for _ in range(2000))
        by = lambda name: [i for i in ids if ours[i]["dataset"] == name]  # noqa: E731
        out.append({
            "id": key, "setup": setup, "check": rule, "engine": engine, "prompts": len(ids),
            "ours_tok_s": round(speed([ours[i] for i in ids]), 1),
            "dflash_tok_s": round(speed([dflash[i] for i in ids]), 1),
            "same_job": ours_base is None and dflash_base is None,
            "ours_vs_dflash": round(ratio(ids), 2), "low": round(boot[50], 2), "high": round(boot[1949], 2),
            "gsm8k": round(ratio(by("gsm8k")), 2) if by("gsm8k") else None,
            "humaneval": round(ratio(by("humaneval")), 2) if by("humaneval") else None,
            "run": ", ".join(dict.fromkeys([ours_spec[0], dflash_spec[0]])),
        })
    return out


# --- Natural-language prompt sets, 40 prompts each (Spec-Bench), L40S ---------------
# None of these prompts was used to quantize the replica. Each method is a speedup over
# the BF16 run in its own job; the interval is over prompts.
NL40 = {"direct": "r40L_direct", "relaxed": "r40L_relaxed", "hier": ["r40L_adapt", "r40L_hier2"]}
NL40_NAMES = {"chat": "Chat (MT-Bench)", "translation": "Translation", "summarization": "Summarization",
              "qa": "Question answering", "rag": "Retrieval-augmented"}


def nl40():
    import random

    def rows_of(run, dataset, mode, delta=None, cap=None):
        kwargs = dict(mode=mode, dataset=dataset)
        if delta is not None:
            kwargs["delta"] = delta
        if cap is not None:
            kwargs["cap"] = cap
        return {r["prompt_id"]: r for r in select(run, **kwargs)}

    out = []
    for dataset, name in NL40_NAMES.items():
        for rule, delta, dflash_run in (("Exact", 0.0, NL40["direct"]), ("Relaxed, delta 1.0", 1.0, NL40["relaxed"])):
            dflash, dflash_base = rows_of(dflash_run, dataset, "direct"), rows_of(dflash_run, dataset, "bf16_ar")
            best = None
            for run in NL40["hier"]:
                base = rows_of(run, dataset, "bf16_ar")
                caps = sorted({r["trial"]["schedule"]["buffer_cap"] for r in select(run, mode="hierarchical", delta=delta, dataset=dataset)})
                for cap in caps:
                    ours = rows_of(run, dataset, "hierarchical", delta, cap)
                    ids = sorted(set(ours) & set(base) & set(dflash) & set(dflash_base))
                    if len(ids) < 30:
                        continue
                    ratio = lambda pick: (speed([ours[i] for i in pick]) / speed([base[i] for i in pick])) / (  # noqa: E731
                        speed([dflash[i] for i in pick]) / speed([dflash_base[i] for i in pick]))
                    rng = random.Random(0)
                    boot = sorted(ratio([rng.choice(ids) for _ in ids]) for _ in range(2000))
                    row = {
                        "id": f"l40s-8b.{dataset}.{'relaxed' if delta else 'exact'}", "setup": "L40S · Qwen3-8B",
                        "dataset": name, "check": rule, "prompts": len(ids),
                        "ours_x": round(speed([ours[i] for i in ids]) / speed([base[i] for i in ids]), 2),
                        "dflash_x": round(speed([dflash[i] for i in ids]) / speed([dflash_base[i] for i in ids]), 2),
                        "ours_vs_dflash": round(ratio(ids), 2), "low": round(boot[50], 2), "high": round(boot[1949], 2),
                        "ours_tok_s": round(speed([ours[i] for i in ids]), 1),
                        "settings": f"two servers, {'self-sizing buffer up to' if 'adapt' in run else 'buffer'} {cap}",
                        "run": f"{run}, {dflash_run}",
                    }
                    if best is None or row["ours_vs_dflash"] > best["ours_vs_dflash"]:
                        best = row
            if best:
                out.append(best)
    return out


# Jobs that ran stock DFlash and the one-server hierarchy on the same machine, so their
# ratio needs no BF16 run in between. The larger one is used when both exist.
PAIRS = {"l40s-8b": ["calL_pair"]}


def pairs():
    import random

    rows = []
    for slug, runs in PAIRS.items():
        for run in runs:
            dflash = {r["prompt_id"]: r for r in select(run, mode="direct", block=16)}
            ours = {r["prompt_id"]: r for r in select(run, mode="head_to_replica")}
            ids = sorted(set(dflash) & set(ours))
            if len(ids) < 16:
                continue
            ratio = lambda pick: speed([ours[i] for i in pick]) / speed([dflash[i] for i in pick])  # noqa: E731
            rng = random.Random(0)
            boot = sorted(ratio([rng.choice(ids) for _ in ids]) for _ in range(4000))
            rows.append({
                "id": slug, "run": run, "prompts": len(ids), "ratio": round(ratio(ids), 2),
                "low": round(boot[100], 2), "high": round(boot[3899], 2),
                "dflash_tok_s": round(speed(list(dflash.values())), 1),
                "ours_tok_s": round(speed(list(ours.values())), 1),
            })
            break
    return rows


for name, rows in (("extras", extras()), ("pairs", pairs()), ("heldout", heldout()), ("nl40", nl40()),
                   ("headline", headline()),
                   ("accuracy", accuracy()),
                   ("regime", regime()), ("why", why()), ("bybench", bybench())):
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": META}, indent=1, allow_nan=False) + "\n")
    print(name, len(rows), "rows")
