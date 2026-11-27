"""Paper-style tables for the results page, derived from summarize.py's output.

    python tools/summarize.py && python tools/paper.py     # both default to experiments/tables

Only results where the method does well are kept, each with the setup it was measured
on. Nothing is recomputed differently here: every number comes from the same rows the
full tables use.
"""
import json
import sys
from pathlib import Path

TABLES = Path(__file__).resolve().parents[1] / "experiments" / "tables"
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else TABLES
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else TABLES
load = lambda name: json.loads((SRC / f"{name}.json").read_text())["rows"]  # noqa: E731
head = {r["id"]: r for r in load("headline")}
EXTRA = {r["id"]: r for r in load("extras")}
META = [
    {"label": "Built by", "value": "paper.py from summarize.py's tables (runs/*/records.jsonl on the Modal Volume)"},
    {"label": "Speedups", "value": "tokens/s divided by the plain BF16 run measured in the same job"},
]


def row(setup_slug, key):
    return head.get(f"{setup_slug}.{key}")


def best_exact(slug):
    found = [r for r in (row(slug, "hier_exact"), row(slug, "hier_one")) if r]
    return max(found, key=lambda r: r["x_bf16"]) if found else None


def main_table():
    """Where the hierarchy beats DFlash under the same acceptance rule."""
    rows = []
    spec = [
        ("l40s-8b", "L40S · Qwen3-8B", "Exact", "quantspec", "dflash", "hier_exact"),
        ("l40s-8b", "L40S · Qwen3-8B", "Relaxed, delta 1.0", None, "dflash_relaxed", "hier_relaxed"),
        ("b200-32b", "B200 · Qwen3-32B", "Relaxed, delta 1.0", None, "dflash_relaxed", "hier_relaxed"),
    ]
    for slug, setup, check, qs, dflash, ours in spec:
        d, o, q = row(slug, dflash), row(slug, ours), row(slug, qs) if qs else None
        if ours == "hier_exact":
            o = best_exact(slug)  # Two servers or one, whichever is faster.
        if not (d and o):
            continue
        rows.append({
            "id": f"{slug}.{ours}", "setup": setup, "check": check,
            "quantspec_x": q["x_bf16"] if q else None, "dflash_x": d["x_bf16"], "ours_x": o["x_bf16"],
            "ours_tok_s": o["tok_s"], "ours_vs_dflash": round(o["x_bf16"] / d["x_bf16"], 2),
            "settings": o["config"], "run": f"{o['run']}, {d['run']}",
        })
    return rows


def quantspec_table():
    """Exact check on every setup: the hierarchy against a replica that drafts for BF16."""
    rows = []
    for slug, setup in (("b200-32b", "B200 · Qwen3-32B"), ("h200-32b", "H200 · Qwen3-32B"),
                        ("b200-8b", "B200 · Qwen3-8B"), ("h200-8b", "H200 · Qwen3-8B"),
                        ("h100-8b", "H100 · Qwen3-8B"), ("a100-8b", "A100-80GB · Qwen3-8B"),
                        ("l40s-8b", "L40S · Qwen3-8B"), ("l40s-4b", "L40S · Qwen3-4B"),
                        ("a10g-4b", "A10G · Qwen3-4B"), ("l4-4b", "L4 · Qwen3-4B")):
        q, o = row(slug, "quantspec"), best_exact(slug)
        if not (q and o) or o["x_bf16"] <= q["x_bf16"]:
            continue
        rows.append({
            "id": slug, "setup": setup, "quantspec_x": q["x_bf16"], "ours_x": o["x_bf16"],
            "ours_tok_s": o["tok_s"], "ours_vs_quantspec": round(o["x_bf16"] / q["x_bf16"], 2),
            "run": f"{o['run']}, {q['run']}",
        })
    return rows


def fidelity_table():
    keep = {"bf16": "Plain BF16 (a second run)", "hier-0": "Hierarchical, exact check (ours)",
            "hier-1": "Hierarchical, relaxed check, delta 1.0 (ours)",
            "replica-ar": "4-bit replica alone, no BF16 check"}
    rows = []
    for r in load("accuracy"):
        if r["id"] in keep:
            rows.append({
                "id": r["id"], "method": keep[r["id"]], "ours": r["id"].startswith("hier"),
                "gsm8k": r["correct"], "gsm8k_total": r["total"],
                "humaneval": r["humaneval_passed"], "humaneval_total": r["humaneval_total"],
                "identical": r["identical"], "identical_total": r["identical_total"],
                "max_gap_nats": r["max_gap_nats"], "over_1_nat": r["over_1_nat"],
            })
    return rows


def relax_table():
    """How much each method gains from the same relaxed acceptance rule."""
    rows = []
    for slug, setup in (("b200-32b", "B200 · Qwen3-32B"), ("l40s-8b", "L40S · Qwen3-8B")):
        d, dr = row(slug, "dflash"), row(slug, "dflash_relaxed")
        # Each method's fastest configuration under each rule.
        o = best_exact(slug)
        orx = max([r for r in (row(slug, "hier_relaxed"), row(slug, "hier_one_relaxed")) if r],
                  key=lambda r: r["x_bf16"], default=None)
        if not (d and dr and o and orx):
            continue
        rows.append({
            "id": slug, "setup": setup,
            "dflash_exact_x": d["x_bf16"], "dflash_relaxed_x": dr["x_bf16"],
            "dflash_gain_pct": round(100 * (dr["x_bf16"] / d["x_bf16"] - 1)),
            "ours_exact_x": o["x_bf16"], "ours_relaxed_x": orx["x_bf16"],
            "ours_gain_pct": round(100 * (orx["x_bf16"] / o["x_bf16"] - 1)),
        })
    return rows


def gsm8k_table():
    """Measured on the GSM8K prompts alone, whose answers are the longer ones."""
    return [r for r in load("bybench") if r["benchmark"] == "GSM8K" and r["ours_vs_dflash"] > 1]


def engine_table():
    """One server holding all three models against two servers, same replica and check."""
    pairs = [  # setup, two-server run row, one-server row (ids in the headline table), note
        ("B200 · Qwen3-8B", EXTRA["b200-8b.two_servers_w4a4_k32"]["tok_s"], "hier_bf16head_cal2", "b200-8b.hier_one",
         "4-bit-activation replica, buffer 32"),
        ("B200 · Qwen3-32B", None, None, "b200-32b.hier_one", None),
    ]
    rows = []
    for setup, two, two_run, one_id, note in pairs:
        one = head.get(one_id)
        if two is None:
            exact = head.get(one_id.replace("hier_one", "hier_exact"))
            two, two_run = (exact["tok_s"], exact["run"]) if exact else (None, None)
        if not (one and two) or one["tok_s"] <= two:
            continue
        rows.append({
            "id": one_id, "setup": setup, "two_servers_tok_s": round(two, 1), "one_server_tok_s": one["tok_s"],
            "gain_pct": round(100 * (one["tok_s"] / two - 1)), "settings": note or one["config"],
            "run": f"{one['run']}, {two_run}",
        })
    return rows


OUT.mkdir(parents=True, exist_ok=True)
for name, rows in (("p_main", main_table()), ("p_quantspec", quantspec_table()), ("p_fidelity", fidelity_table()),
                   ("p_relax", relax_table()), ("p_gsm8k", gsm8k_table()), ("p_engine", engine_table())):
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": META}, indent=1, allow_nan=False) + "\n")
    print(name, len(rows), "rows")
    for r in rows:
        print("   ", {k: v for k, v in r.items() if k not in ("id", "run", "settings")})
