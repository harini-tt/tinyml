"""Prepare timing and hierarchy trace inputs for the locked 296-prompt candidate."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

MATH_CODE_SHA = "b3521d3e553d1d8907d29bb847231333807a895248f51bb5c78b90de40bde30f"
CHAT_SHA = "0604c86040ca56c5c5dbf6886f837f858198ea6ed5483757d8b0086d1c036c89"
MODELS = ("qwen3-8b", "qwen3-4b", "llama31-8b", "gemma4-12b")


def locked_rows(path: Path, sha: str) -> list[dict]:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Manifest does not match its registered hash: {path}")
    return [json.loads(line) for line in data.splitlines()]


def save_rows(path: Path, rows: list[dict]) -> None:
    with path.open("x") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")


def prepare(model: str, checkout: Path, label: str) -> None:
    name = f"study.pilot-{model}-one-server-panel"
    study = f"{name}-no-overlap" if model == "qwen3-4b" else name
    source = (checkout / f"{study}.toml").read_text()
    for key, old, new in (
        ("max_seq_len", 1024, 4096),
        ("max_new_tokens", 256, 2048),
        ("evaluation_per_dataset", 8, "{ gsm8k = 128, humaneval = 128, chat = 40 }"),
    ):
        before = f"\n{key} = {old}\n"
        if source.count(before) != 1:
            raise ValueError(f"Unexpected input {key} in {model}")
        source = source.replace(before, f"\n{key} = {new}\n")
    # The pilot's explicit inner context would override the normal runtime-derived limit.
    source = source.replace('    "--context-length",\n    "1280",\n', "")
    # SGLang needs the 4,096-token study context plus the runtime's 64-token headroom.
    source, matches = re.subn(
        r"(?m)^max_total_tokens = (\d+)$",
        lambda match: f"max_total_tokens = {max(4160, int(match[1]))}",
        source,
    )
    if matches != 1:
        raise ValueError(f"Unexpected KV pool setting in {model}")
    stem = f"study.pilot-{model}-one-server-locked"
    (checkout / f"{stem}.toml").write_text(source)
    trace_file = f"/storage/results/fourmodel-{label}-{model}-verifier.jsonl"
    if source.count("[sglang.extra_env]") != 1:
        raise ValueError(f"Unexpected hierarchy environment in {model}")
    trace = source.replace("[sglang.extra_env]", f'[sglang.extra_env]\nTINYML_HIER_TRACE = "{trace_file}"')
    (checkout / f"{stem}-trace.toml").write_text(trace)

    plan = [
        json.loads(line) for line in
        (checkout / f"pilot-{model}-one-server-panel.jsonl").read_text().splitlines()
    ]
    if [trial["experiment"]["mode"] for trial in plan] != ["direct", "head_to_replica"]:
        raise ValueError(f"Unexpected paired plan for {model}")
    save_rows(checkout / f"pilot-{model}-one-server-locked-trace.jsonl", plan[1:])
    save_rows(checkout / f"pilot-{model}-locked-cap-smoke.jsonl",
              [dict(trial, phase="smoke") for trial in plan])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("math_code", type=Path)
    parser.add_argument("chat", type=Path)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--label", required=True, help="Fresh run label for the trace output")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", args.label):
        parser.error("Use a lowercase alphanumeric label with optional hyphens")

    rows = locked_rows(args.math_code, MATH_CODE_SHA) + locked_rows(args.chat, CHAT_SHA)
    expected = {"gsm8k": 128, "humaneval": 128, "chat": 40}
    if (Counter(row["dataset"] for row in rows) != expected
            or len({row["prompt_id"] for row in rows}) != len(rows)
            or any(row["split"] != "evaluation" for row in rows)):
        raise ValueError("Locked panel has unexpected counts, IDs, or splits")

    save_rows(args.checkout / "pilot-locked-panel.jsonl", rows)
    chat = max((row for row in rows if row["dataset"] == "chat"),
               key=lambda row: len(row["prompt"]))
    save_rows(args.checkout / "pilot-locked-cap-smoke-manifest.jsonl", [dict(chat, split="smoke")])
    for model in MODELS:
        prepare(model, args.checkout, args.label)
    print("Prepared 296 prompts, four paired timing configurations, and four separate trace configurations.")


if __name__ == "__main__":
    main()
