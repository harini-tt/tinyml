"""Build two balanced shards of the full-split extension from the pinned inputs."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from map_full_splits import FULL_COUNTS, full_rows, read_rows
from prepare_locked_panel import MODELS, save_rows

SHARDS = ("s1", "s2")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gsm8k", "humaneval", "spec_bench", "map", "checkout"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()

    full = full_rows(args.gsm8k, args.humaneval, args.spec_bench)
    mapping = json.loads(args.map.read_text())["datasets"]
    locked = read_rows(args.checkout / "pilot-locked-panel.jsonl")
    groups = {shard: [] for shard in SHARDS}
    for dataset, universe in full.items():
        covered = {row["prompt_id"] for row in locked if row["dataset"] == dataset}
        remaining = set(mapping[dataset]["remaining_prompt_ids"])
        if (len(universe) != FULL_COUNTS[dataset] or remaining != set(universe) - covered):
            raise ValueError(f"Full-split map differs from the locked source for {dataset}")
        ordered = sorted(remaining, key=lambda key: hashlib.sha256(key.encode()).digest())
        for i, key in enumerate(ordered):
            groups[SHARDS[i % len(SHARDS)]].append(
                dict(universe[key], dataset=dataset, prompt_id=key, split="evaluation")
            )

    for shard, rows in groups.items():
        counts = Counter(row["dataset"] for row in rows)
        save_rows(args.checkout / f"pilot-full-v1-{shard}-manifest.jsonl", rows)
        count_table = "{ " + ", ".join(f"{name} = {count}" for name, count in counts.items()) + " }"
        for model in MODELS:
            locked_name = f"study.pilot-{model}-one-server-locked"
            base = (args.checkout / f"{locked_name}.toml").read_text()
            text, replacements = re.subn(
                r"(?m)^evaluation_per_dataset = \{[^\n]+\}$",
                f"evaluation_per_dataset = {count_table}", base,
            )
            if replacements != 1 or "TINYML_HIER_TRACE" in text:
                raise ValueError(f"Unexpected locked study for {model}")
            stem = f"study.pilot-{model}-one-server-full-v1-{shard}"
            (args.checkout / f"{stem}.toml").write_text(text)
            events = f"/storage/results/fourmodel-full-v1-{model}-{shard}-verifier.jsonl"
            trace = text.replace("[sglang.extra_env]", f'[sglang.extra_env]\nTINYML_HIER_TRACE = "{events}"')
            (args.checkout / f"{stem}-trace.toml").write_text(trace)
        print(shard, dict(counts))


if __name__ == "__main__":
    main()
