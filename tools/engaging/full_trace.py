"""Count real verifier and drafter work on the full fresh panel under both acceptance rules."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run
from tools.engaging.development import invoke
from tools.engaging.trace_metrics import summarize
from tools.engaging_bench import METHODS, check_records, configuration, digest, identity, panel
from tools.engaging_trace import analyze


def suffix_overlap(rows, trace):
    """Count discarded tokens that match the subsequent corrected output without shifting alignment."""
    by_request = defaultdict(list)
    for cycle in trace:
        by_request[cycle["request"]].append(cycle)
    events = []
    covered_total = 0
    for row in rows:
        tokens = row["token_ids"]
        cursor = 1  # The first completion token is produced by the BF16 prefill.
        covered = set()
        for c in by_request[row["request_ids"][0]]:
            chosen, draft = c["emitted"], c["draft_ids"]
            a = c["accepted"]
            if (
                tokens[cursor : cursor + len(chosen)] != chosen
                or len(draft) != c["drafted"]
                or draft[:a] != chosen[:a]
            ):
                raise ValueError("Misaligned draft or committed IDs in suffix diagnostic")
            cursor += len(chosen)
            if a < len(draft):
                if draft[a] != c["rejected_token"] or draft[a] == chosen[-1]:
                    raise ValueError("Correction token mismatch")
                tail = draft[a + 1 :]
                obs = tokens[cursor : cursor + len(tail)]
                n = next(
                    (i for i, (proposed, real) in enumerate(zip(tail, obs)) if proposed != real), len(obs)
                )
                covered.update(range(cursor, cursor + n))
                events.append(
                    dict(
                        prompt_id=row["prompt_id"],
                        dataset=row["dataset"],
                        discarded=len(tail),
                        observable=len(obs),
                        prefix_match=n,
                        runner_up=c["second"],
                    )
                )
        if cursor != len(tokens):
            raise ValueError("Trace ends early")
        covered_total += len(covered)
    with_tail = [e for e in events if e["observable"]]
    return dict(
        rejections=len(events),
        observable_nonempty_tails=len(with_tail),
        tails_with_at_least={str(k): sum(e["prefix_match"] >= k for e in with_tail) for k in (1, 4, 8, 16)},
        matched_positions_with_overlap=sum(e["prefix_match"] for e in events),
        unique_matched_positions=covered_total,
        fraction_of_visible_tokens=covered_total / sum(len(r["token_ids"]) for r in rows),
        events=events,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--timed", required=True, type=Path)
    parser.add_argument("--method", choices=("hier-exact", "hier-relaxed"))
    args = parser.parse_args()
    out, rep, prior = args.out.resolve(), args.replica.resolve(), args.timed.resolve()
    if args.method:
        method = args.method
        proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
        if proof["job"] != os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Wrong allocation")
        dest = out / method
        study, trial = configuration(method, "confirmation", rep, proof["gpu"], dest)
        study["sglang"]["extra_env"].update(
            TINYML_HIER_TRACE=str(dest / "cycles.jsonl"), TINYML_HIER_MARGIN="0"
        )
        tasks = panel("confirmation")
        counts = run([trial], tasks, study, "sglang", str(dest / "method"))
        if counts != {"ok": len(tasks), "error": 0, "unsupported": 0}:
            raise ValueError(counts)
        return
    out.mkdir(parents=True)
    invoke(["tools.engaging_bench", "smoke", "--replica", str(rep), "--out", str(out)], out / "decoder.log")
    current = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
    before = json.loads((prior / "identity.json").read_text())
    if current != identity(rep) or any(
        current[k] != before[k]
        for k in ("gpu", "replica", "panels", "torch", "cuda", "sglang_source", "model_revisions")
    ):
        raise ValueError("Wrong calibration, hardware family or timing panel")
    if not (prior / "paired.json").is_file():
        raise ValueError("Missing complete prior timing panel")
    tasks = panel("confirmation")
    ids = [r["prompt_id"] for r in tasks]
    write_json(
        out / "design.json",
        dict(
            panel="confirmation",
            script_sha256=digest(Path(__file__)),
            timing_job=before["job"],
            primary="exact rejection persistence; positive lower prompt-bootstrap endpoint and permutation p <= .05",
            permutations="within request and eight-token width bands; terminal check excluded",
        ),
    )
    all_results = {}
    for method in ("hier-exact", "hier-relaxed"):
        dest = out / method
        dest.mkdir()
        log = dest / "run.log"
        invoke(
            [
                "tools.engaging.full_trace",
                "--replica",
                str(rep),
                "--timed",
                str(prior),
                "--out",
                str(out),
                "--method",
                method,
            ],
            log,
        )
        if not any(" constructed over " in l and "(mode=hier)" in l for l in log.read_text().splitlines()):
            raise ValueError("Expected traced hierarchy")
        rows = read_jsonl(dest / "method/records.jsonl")
        timed = read_jsonl(prior / method / "records.jsonl")
        trace = read_jsonl(dest / "cycles.jsonl")
        for rs in (rows, timed):
            check_records(rs, ids)
        baseline = {r["prompt_id"]: r["token_ids"] for r in timed}
        counts = summarize(rows, trace, METHODS[method][3])
        diagnostics = {
            group: analyze([r for r in rows if group == "all" or r["dataset"] == group], trace)
            for group in ("all", "gsm8k", "mbpp")
        }
        all_results[method] = dict(
            trace=counts,
            discarded_suffix=suffix_overlap(rows, trace),
            diagnostics=diagnostics,
            token_identical_to_uninstrumented=sum(r["token_ids"] == baseline[r["prompt_id"]] for r in rows),
            timing_records_sha256=digest(prior / method / "records.jsonl"),
            trace_sha256=digest(dest / "cycles.jsonl"),
        )
    write_json(out / "summary.json", all_results)


if __name__ == "__main__":
    main()
