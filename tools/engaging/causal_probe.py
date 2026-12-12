"""Perturb future tokens in the graph that made a flagged decision, then restore it."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run
from tinyml_sglang.causality import prompt_key
from tools.engaging.development import invoke
from tools.engaging.flag_trace import flagged_prompts, locate
from tools.engaging_bench import (
    METHODS,
    check_records,
    check_trace,
    configuration,
    digest,
    panel,
)


def plan(events, original):
    targets = {}
    for event in events:
        name = event["prompt_id"]
        row = original[name]
        plen = row["prompt_tokens"]
        pos = event["position"]
        history = event["history"]
        if len(history) != plen + pos or history[plen:] != row["token_ids"][:pos]:
            raise ValueError("Original history does not reproduce")
        key = prompt_key(history[:plen])
        entry = targets.setdefault(key, dict(prompt_id=name, targets={}))
        if entry["prompt_id"] != name:
            raise ValueError("Nonunique prompt")
        for index in (1, 8, 24, 55):
            if index < len(row["token_ids"]):
                entry["targets"].setdefault(str(plen + index - 1), [])
        entry["targets"][str(plen + pos - 1)] = sorted(
            {
                event["chosen"],
                event["hf"]["full_sequence"]["argmax"],
                event["native"]["greedy"],
            }
        )
    return targets


def classify(event):
    noise = event["duplicate"]["max_abs"]
    return dict(
        future_leakage=event["future_effect_on_prefix"]["max_abs"] > noise,
        earlier_self_leakage=event["self_effect_on_prefix"]["max_abs"] > noise,
        valid_positive=event["self_effect_at_cut"]["max_abs"] > noise,
        valid_suffix=event["future_effect_on_suffix"]["max_abs"] > noise,
        restored=event["restored"]["max_abs"] <= noise,
    )


def summarize(events, dest, original, method):
    rows = read_jsonl(dest / "method/records.jsonl")
    trac = read_jsonl(dest / "cycles.jsonl")
    probes = read_jsonl(dest / "interventions.jsonl")
    check_records(rows, sorted({e["prompt_id"] for e in events}))
    proof = check_trace(rows, trac, METHODS[method][3])
    windows = read_jsonl(dest / "windows.jsonl")
    windows_by_key = {(w["request"], w["start"]): w["ids"] for w in windows}
    grouped = defaultdict(list)
    for c in trac:
        grouped[c["request"]].append(c)
    by_id = {r["prompt_id"]: r for r in rows}
    for r in rows:
        previous = r["token_ids"][0]
        for cycle in grouped[r["request_ids"][0]]:
            block = windows_by_key[cycle["request"], cycle["start"]]
            kept = cycle["emitted"][: max(cycle["committed"] - 1, 0)]
            if (
                len(block) != METHODS[method][3]
                or block[0] != previous
                or block[1 : 1 + len(kept)] != kept
            ):
                raise ValueError("Saved verifier window differs from committed history")
            previous = cycle["emitted"][-1]
    if len(windows) != len(trac) and len(windows) != sum(
        len(grouped[r["request_ids"][0]]) for r in rows
    ):
        raise ValueError("Window sequence incomplete")
    indexed = {}
    ordinary = []
    for e in probes:
        row = by_id[e["prompt_id"]]
        if row["request_ids"] != [e["request"]]:
            raise ValueError("Wrong request")
        cycles = grouped[e["request"]]
        n, c = next((n, c) for n, c in enumerate(cycles) if c["start"] == e["start"])
        if c["drafted"] != e["count"] or e["cut"] >= c["drafted"]:
            raise ValueError("Misaligned intervention")
        pos = e["start"] - row["prompt_tokens"] + 1 + e["cut"]
        kept = e["cut"] < c["committed"]
        report = dict(
            prompt_id=e["prompt_id"],
            position=pos,
            cycle=n,
            actual_history=kept,
            after_rollback=bool(
                n and cycles[n - 1]["accepted"] < cycles[n - 1]["drafted"]
            ),
            same_original_history=(
                kept
                and row["token_ids"][:pos]
                == original[e["prompt_id"]]["token_ids"][:pos]
            ),
            mechanism=classify(e),
            **{k: v for k, v in e.items() if k not in ("prompt_id", "request")},
        )
        ordinary.append(report)
        if kept:
            key = (e["prompt_id"], pos)
            if key in indexed:
                raise ValueError("Repeated committed position")
            indexed[key] = report
    flagged = []
    for e in events:
        r = by_id[e["prompt_id"]]
        case = locate(
            r, grouped[r["request_ids"][0]], e, original[e["prompt_id"]]["token_ids"]
        )
        probe = indexed.get((e["prompt_id"], e["position"]))
        if (
            probe is None
            and "index_in_check" in case
            and case["index_in_check"] < METHODS[method][3] - 1
        ):
            raise ValueError("Missed an eligible committed decision")
        flagged.append(dict(decision=case, probe=probe))
    if not ordinary or not any(r["actual_history"] for r in ordinary):
        raise ValueError("Counterfactual never ran")
    return dict(
        proof=proof,
        windows_sha256=digest(dest / "windows.jsonl"),
        flagged=flagged,
        probes=ordinary,
        per_request_sha256=digest(dest / "method/records.jsonl"),
        cycles_sha256=digest(dest / "cycles.jsonl"),
        probes_sha256=digest(dest / "interventions.jsonl"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adjudication", required=True, type=Path)
    p.add_argument("--original", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--replica", required=True, type=Path)
    p.add_argument("--method", choices=("hier-exact", "hier-relaxed"))
    args = p.parse_args()
    doc = json.loads(args.adjudication.read_text())
    methods = ["hier-exact", "hier-relaxed"]
    phase = "evaluation"
    out = args.out.resolve()
    if args.method:
        m = args.method
        dest = out / m
        study, trial = configuration(m, phase, args.replica, doc["device"], dest)
        study["sglang"]["extra_env"].update(
            TINYML_CAUSAL_PROBE=str(dest / "targets.json"),
            TINYML_HIER_TRACE=str(dest / "cycles.jsonl"),
            TINYML_HIER_MARGIN="0",
        )
        requested = {e["prompt_id"] for e in doc["events"] if e["method"] == m}
        prompts = flagged_prompts(study, panel(phase), requested)
        counts = run([trial], prompts, study, "sglang", str(dest / "method"))
        if counts != {"ok": len(prompts), "unsupported": 0, "error": 0}:
            raise ValueError(counts)
        return
    out.mkdir(parents=True)
    invoke(
        [
            "tools.engaging_bench",
            "smoke",
            "--replica",
            str(args.replica),
            "--out",
            str(out),
        ],
        out / "smoke.log",
    )
    proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
    before = json.loads((args.original / "identity.json").read_text())
    if proof["job"] != os.environ["SLURM_JOB_ID"] or any(
        proof[k] != before[k]
        for k in (
            "gpu",
            "model_revisions",
            "sglang_source",
            "torch",
            "cuda",
            "replica",
            "panels",
        )
    ):
        raise ValueError("Allocation differs from original study")
    report = {}
    for m in methods:
        events = [e for e in doc["events"] if e["method"] == m]
        if not events:
            continue
        source = args.original / m / "records.jsonl"
        if digest(source) != doc["input_sha256"][m]:
            raise ValueError("Original output changed")
        original = {r["prompt_id"]: r for r in read_jsonl(source)}
        dest = out / m
        dest.mkdir()
        write_json(dest / "targets.json", plan(events, original))
        invoke(
            [
                "tools.engaging.causal_probe",
                "--method",
                m,
                "--out",
                str(out),
                "--original",
                str(args.original),
                "--replica",
                str(args.replica),
                "--adjudication",
                str(args.adjudication),
            ],
            dest / "run.log",
        )
        report[m] = summarize(events, dest, original, m)
    write_json(
        out / "causal-diagnostic.json",
        dict(
            job=proof["job"],
            original_job=before["job"],
            original_adjudication_sha256=digest(args.adjudication),
            methods=report,
            script_sha256=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
