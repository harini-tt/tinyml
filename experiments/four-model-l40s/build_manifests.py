"""Regenerate the corrected pilot manifests from the original benchmark inputs."""

import argparse
import hashlib
import json
from pathlib import Path

CHAT_CATEGORIES = {
    "writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities",
}
DATASETS = ("gsm8k", "humaneval", "chat")
QWEN_REPRO_PROMPT = "gsm8k/9f26fa920d697df7"


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("x") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")


def pilot_order(row: dict) -> bytes:
    return hashlib.sha256(f'one-server-pilot-v1/{row["prompt_id"]}'.encode()).digest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path, help="Team volume's original evaluation.jsonl")
    parser.add_argument("spec_bench", type=Path, help="Pinned Spec-Bench question.jsonl")
    parser.add_argument("output", type=Path, help="Root of the prepared checkout")
    args = parser.parse_args()

    evaluations = read_rows(args.evaluation)
    chat = [
        {
            "prompt_id": f'chat/{row["question_id"]}',
            "dataset": "chat",
            "split": "evaluation",
            "prompt": row["turns"][0],
            "category": row["category"],
        }
        for row in read_rows(args.spec_bench)
        if row["category"] in CHAT_CATEGORIES
    ]
    if len(chat) != 80:
        raise ValueError(f"Expected 80 Spec-Bench chat prompts, found {len(chat)}")
    cohorts = [
        sorted((row for row in evaluations + chat if row["dataset"] == name), key=pilot_order)[:8]
        for name in DATASETS
    ]
    if any(len(rows) != 8 for rows in cohorts):
        raise ValueError("Each dataset must provide at least eight prompts")
    panel = [row for group in zip(*cohorts, strict=True) for row in group]
    if panel[0]["prompt_id"] != QWEN_REPRO_PROMPT:
        raise ValueError("The evaluation manifest differs from the original pilot input")
    write_rows(args.output / "pilot-one-server-panel.jsonl", panel)
    write_rows(args.output / "pilot-qwen3-4b-single-prompt-manifest.jsonl", panel[:1])


if __name__ == "__main__":
    main()
