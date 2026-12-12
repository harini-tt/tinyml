"""Locate independent BF16 replay discrepancies inside actual hierarchy decisions."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run, validate_manifest
from tools.engaging.development import invoke
from tools.engaging_bench import METHODS, check_records, check_trace, configuration, digest, identity, panel


def flagged_prompts(study, rows, requested):
    """Bind a diagnostic run to precisely the adjudicated subset of the original panel."""
    chosen = [r for r in rows if r["prompt_id"] in requested]
    if not requested or {r["prompt_id"] for r in chosen} != requested:
        raise ValueError("Adjudication requests an empty or unknown prompt subset")
    counts = Counter(r["dataset"] for r in chosen)
    study.update(datasets=list(counts), evaluation_per_dataset=dict(counts))
    validate_manifest(chosen, "evaluation", study)
    return chosen


def locate(row, cycles, event, original_ids):
    i = event["position"]
    generated = row["token_ids"]
    out = dict(
        prompt_id=row["prompt_id"],
        position=i,
        original=original_ids[i],
        same_history=len(generated) > i and generated[:i] == original_ids[:i],
        whole_sequence_identical=generated == original_ids,
    )
    if not out["same_history"]:
        out["first_divergence"] = next(
            (j for j, (a, b) in enumerate(zip(generated, original_ids)) if a != b),
            min(len(generated), len(original_ids)),
        )
        return out
    out["traced_token"] = generated[i]
    if not i:
        return dict(out, decision="bf16_prefill")
    cursor = 1
    for n, c in enumerate(cycles):
        if cursor + c["committed"] <= i:
            cursor += c["committed"]
            continue
        j = i - cursor
        if generated[i] != c["emitted"][j] or j > c["accepted"]:
            raise ValueError("Mismatched trace location")
        accepted = j < c["accepted"]
        if accepted and (
            c["stop_mismatches"][j]
            or (not c["argmax_matches"][j] and (c["delta"] == 0 or c["gaps"][j] > c["delta"] + 1e-4))
        ):
            raise ValueError("Worker accepted a token that violates its own policy")
        return dict(
            out,
            cycle=n,
            decision="accepted" if accepted else "bf16_correction",
            index_in_check=j,
            proposed=c["drafted"],
            accepted=c["accepted"],
            previous_check_rejected=bool(n and cycles[n - 1]["accepted"] < cycles[n - 1]["drafted"]),
            proposed_token=generated[i] if accepted else c["rejected_token"],
            proposed_gap=c["gaps"][j],
            proposed_matches_argmax=c["argmax_matches"][j],
            proposed_stop_disagreement=c["stop_mismatches"][j],
        )
    raise ValueError("No trace decision for a visible generated token")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--adjudication", type=Path, required=True)
    p.add_argument("--replica", type=Path, required=True)
    p.add_argument("--panel", choices=("evaluation", "confirmation", "extension"), required=True)
    p.add_argument("--method", choices=("hier-exact", "hier-relaxed"))
    args = p.parse_args()
    out = args.out.resolve()
    doc = json.loads(args.adjudication.read_text())
    events = defaultdict(list)
    for e in doc["events"]:
        if e["method"] in ("hier-exact", "hier-relaxed"):
            events[e["method"]].append(e)
    if args.method:
        method = args.method
        wanted = {e["prompt_id"] for e in events[method]}
        phase = "confirmation" if args.panel == "extension" else args.panel
        study, trial = configuration(method, phase, args.replica, doc["device"], out)
        raw = panel(args.panel)
        prompts = flagged_prompts(study, raw, {p["prompt_id"] for p in raw} if args.panel == "extension" else wanted)
        study["sglang"]["extra_env"].update(
            TINYML_HIER_TRACE=str(out / method / "cycles.jsonl"), TINYML_HIER_MARGIN="0"
        )
        counts = run([trial], prompts, study, "sglang", str(out / method / "method"))
        if counts != {"ok": len(prompts), "error": 0, "unsupported": 0}:
            raise ValueError(counts)
        return
    out.mkdir(parents=True)
    invoke(
        ["tools.engaging_bench", "smoke", "--replica", str(args.replica), "--out", str(out)],
        out / "smoke.log",
    )
    before = json.loads((args.prior / "identity.json").read_text())
    now = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
    if (
        now != identity(args.replica)
        or now["gpu"] != doc["device"]
        or any(
            now[k] != before[k]
            for k in (
                "source",
                "model_revisions",
                "sglang_source",
                "torch",
                "cuda",
                "replica",
                "panels",
                "gpu",
            )
        )
    ):
        raise ValueError("Expected the original hierarchy source, hardware and checkpoints")
    results = {}
    for method, positions in events.items():
        orig_file = args.prior / method / "records.jsonl"
        if digest(orig_file) != doc["input_sha256"][method]:
            raise ValueError("Original outputs changed")
        dest = out / method
        dest.mkdir()
        invoke(
            [
                "tools.engaging.flag_trace",
                "--method",
                method,
                "--prior",
                str(args.prior),
                "--panel",
                args.panel,
                "--adjudication",
                str(args.adjudication),
                "--out",
                str(out),
                "--replica",
                str(args.replica),
            ],
            dest / "run.log",
        )
        original = {r["prompt_id"]: r["token_ids"] for r in read_jsonl(orig_file)}
        traced = read_jsonl(dest / "method/records.jsonl")
        wanted = {e["prompt_id"] for e in positions}
        ids = [p["prompt_id"] for p in panel(args.panel) if args.panel == "extension" or p["prompt_id"] in wanted]
        check_records(traced, ids)
        if [r["prompt_id"] for r in traced] != ids:
            raise ValueError("Tracing changed the original input order")
        trace = read_jsonl(dest / "cycles.jsonl")
        proof = check_trace(traced, trace, METHODS[method][3])
        by_req = defaultdict(list)
        for c in trace:
            by_req[c["request"]].append(c)
        by_id = {r["prompt_id"]: r for r in traced}
        diagnoses = []
        for e in positions:
            r = by_id[e["prompt_id"]]
            diagnoses.append(locate(r, by_req[r["request_ids"][0]], e, original[r["prompt_id"]]))
        results[method] = dict(proof=proof, cases=diagnoses, trace_sha256=digest(dest / "cycles.jsonl"),
                               prompts=len(traced), identical_full_sequences=sum(r["token_ids"] == original[r["prompt_id"]] for r in traced))
    write_json(
        out / "flag-decisions.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],
            original_job=before["job"],
            adjudication_sha256=digest(args.adjudication),
            methods=results,
            script_sha256=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
