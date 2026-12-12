"""Explain where a mode's output first differs from BF16 greedy: near-tie or real error?

An exact scheme can still differ from a BF16 run when two tokens are almost tied at
BF16's maximum: different graphs or batch shapes break the tie differently. A real bug
looks different, because BF16 then clearly prefers its own token. For every prompt whose
tokens differ, this asks the BF16 server how far the other mode's token was below
BF16's best at the first differing position.

    python -m sglang_engine.divergence --study configs/study.sglang.toml --model qwen3_8b \
        --records runs/NAME/records.jsonl --manifest data/manifests/calibration.jsonl \
        --output runs/NAME/divergence.json
"""

import argparse
import json
from pathlib import Path

NEAR_TIE = 0.25  # Nats. Launch-to-launch BF16 runs already disagree at gaps this small.


def divergences(rows: list[dict]) -> list[dict]:
    """First difference from the same file's bf16_ar tokens, per mode and prompt."""
    reference, found = {}, []
    for row in rows:
        if row["status"] == "ok" and row["trial"]["experiment"]["mode"] == "bf16_ar":
            reference.setdefault(row["prompt_id"], tuple(row["token_ids"]))
    seen = set()
    for row in rows:
        mode, prompt = row["trial"]["experiment"]["mode"], row["prompt_id"]
        key = (row["experiment_id"], prompt)
        if row["status"] != "ok" or mode == "bf16_ar" or prompt not in reference or key in seen:
            continue
        seen.add(key)
        tokens, expected = tuple(row["token_ids"]), reference[prompt]
        shared = min(len(tokens), len(expected))
        index = next((i for i in range(shared) if tokens[i] != expected[i]), shared)
        if tokens == expected:
            index = None
        entry = {"experiment_id": row["experiment_id"], "prompt_id": prompt, "index": index}
        if index is not None and index < shared:
            entry.update(history=expected[:index], token=tokens[index], bf16=expected[index])
        found.append(entry)
    return found


def summarize(entries: list[dict]) -> dict:
    """Counts per experiment: identical, near-tie, clear disagreement, length-only."""
    summary = {}
    for entry in entries:
        counts = summary.setdefault(
            entry["experiment_id"],
            {"prompts": 0, "identical": 0, "near_tie": 0, "clear": 0, "length_only": 0, "gaps": []},
        )
        counts["prompts"] += 1
        if entry["index"] is None:
            counts["identical"] += 1
        elif "gap" not in entry:
            counts["length_only"] += 1  # One output is a prefix of the other.
        else:
            # Gaps are differences of float logprobs: allow for rounding at the threshold.
            counts["near_tie" if entry["gap"] <= NEAR_TIE + 1e-4 else "clear"] += 1
            counts["gaps"].append(round(entry["gap"], 4))
    for counts in summary.values():
        counts["gaps"].sort()
    return summary


def main(argv=None):  # UNTESTED: launches a real server.
    from steve.config import Experiment, load_study
    from benchmarks.datasets import format_prompt
    from steve.utils import read_jsonl

    from .runtime import sglang_runtime

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", default="configs/study.toml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--records", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    study = load_study(args.study)
    prompts = {row["prompt_id"]: row for row in read_jsonl(args.manifest)}
    # Several files (comma-separated) are read as one, so the BF16 rows can come from
    # another run of the same prompts.
    rows = [json.loads(line) for path in args.records.split(",") for line in open(path)]
    entries = divergences(rows)
    experiment = Experiment(args.model, "bf16_ar")
    runtime = sglang_runtime(experiment, study)
    try:
        engine = runtime.engine(experiment)
        for entry in entries:
            if "token" not in entry:
                continue
            prefix = runtime.encode(format_prompt(prompts[entry["prompt_id"]]), study["thinking"])
            row = engine.score(prefix + tuple(entry.pop("history")), (entry["token"],), 5).rows[0]
            best = max(value for _, value in row.top)
            chosen = dict(row.top).get(entry["token"], row.candidate_logprob)
            entry.update(gap=best - chosen, bf16_top=[list(pair) for pair in row.top])
    finally:
        runtime.close()
    result = {"near_tie_nats": NEAR_TIE, "summary": summarize(entries), "prompts": entries}
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary"]))
    return result


if __name__ == "__main__":
    main()
