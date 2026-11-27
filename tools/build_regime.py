"""Build the data-regime manifest from Spec-Bench (hemingkx/Spec-Bench question.jsonl).

    python -I build_regime.py QUESTION_JSONL OUTPUT_DIR [PER_DATASET]

Six ungraded prompt sets, first turn only, PER_DATASET prompts each (default 16):
  chat           MT-Bench questions, two from each of its eight categories
  translation, summarization, qa, rag     the Spec-Bench categories of the same name
  longform       MT-Bench writing/humanities/stem questions with an explicit length request
Selection is deterministic: lowest question ids first.
"""
import hashlib
import json
import sys
from pathlib import Path

source, output, per = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 16
rows = sorted((json.loads(line) for line in source.open()), key=lambda r: r["question_id"])
by = {}
for r in rows:
    by.setdefault(r["category"], []).append(r)
MT = ("writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities")
LONG_SUFFIX = "\n\nWrite a thorough, detailed response of at least 1,000 words."

def row(dataset, r, prompt=None):
    return {
        "prompt_id": f"{dataset}/{r['question_id']}",
        "dataset": dataset,
        "split": "calibration",
        "prompt": prompt or r["turns"][0],
        "category": r["category"],
        "source": "spec_bench",
    }

out = []
share = per // len(MT)
out += [row("chat", r) for c in MT for r in by[c][:share]]
for name in ("translation", "summarization", "qa", "rag"):
    out += [row(name, r) for r in by[name][:per]]
long_sources = by["writing"][: per // 2] + by["humanities"][: per // 4] + by["stem"][: per // 4]
out += [row("longform", r, r["turns"][0] + LONG_SUFFIX) for r in long_sources]
assert len({r["prompt_id"] for r in out}) == len(out)
output.mkdir(parents=True, exist_ok=True)
(output / "regime.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
counts = {}
for r in out:
    counts[r["dataset"]] = counts.get(r["dataset"], 0) + 1
(output / "regime.provenance.json").write_text(json.dumps({
    "source": "https://github.com/hemingkx/Spec-Bench data/spec_bench/question.jsonl",
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "selection": "lowest question_id first; first turn only",
    "longform_suffix": LONG_SUFFIX,
    "counts": counts,
}, indent=2) + "\n")
print(counts, "->", output / "regime.jsonl")
