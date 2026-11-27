"""Build a larger prompt set for quantizing the replica, disjoint from both other sets.

    python tools/build_quantcal.py [GSM8K_COUNT]        # default 256

data.prepare shuffles each benchmark with the study seed and takes the first prompts for
the calibration manifest and the next ones for the evaluation manifest. This takes the
prompts after those: GSM8K_COUNT from GSM8K and every HumanEval problem that is left
(20). Nothing in it is ever used to measure speed or accuracy, so a replica quantized on
BF16's outputs for these prompts is tested on prompts it has not seen.
Writes data/manifests/quantcal.jsonl (not tracked; upload it to the Modal Volume).
"""
import hashlib
import json
import random
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
study = tomllib.loads((ROOT / "study.sglang.toml").read_text())
used = {name: study["calibration_per_dataset"] + study["evaluation_per_dataset"] for name in ("gsm8k", "humaneval")}
gsm8k_count = int(sys.argv[1]) if len(sys.argv) > 1 else 256
rows = []
for dataset in ("gsm8k", "humaneval"):
    normalized = []
    for line in (ROOT / "data" / "raw" / f"{dataset}.jsonl").open():
        row = json.loads(line)
        if dataset == "gsm8k":
            identifier = "gsm8k/" + hashlib.sha256(row["question"].encode()).hexdigest()[:16]
            normalized.append({"prompt_id": identifier, "dataset": dataset, "prompt": row["question"],
                               "answer": row["answer"]})
        else:
            normalized.append({"prompt_id": row["task_id"], "dataset": dataset, "prompt": row["prompt"],
                               "entry_point": row["entry_point"], "test": row["test"]})
    normalized.sort(key=lambda r: r["prompt_id"])
    random.Random(f"{study['seed']}:{dataset}").shuffle(normalized)  # Same order as data.prepare.
    rest = normalized[used[dataset]:]
    rows += rest[:gsm8k_count] if dataset == "gsm8k" else rest
taken = {r["prompt_id"] for r in rows}
for name in ("calibration", "evaluation"):
    other = {json.loads(line)["prompt_id"] for line in (ROOT / "data" / "manifests" / f"{name}.jsonl").open()}
    assert not taken & other, f"overlap with the {name} manifest"
path = ROOT / "data" / "manifests" / "quantcal.jsonl"
path.write_text("".join(json.dumps(dict(r, split="calibration")) + "\n" for r in rows))
counts = {d: sum(r["dataset"] == d for r in rows) for d in ("gsm8k", "humaneval")}
print(counts, "->", path.relative_to(ROOT))
