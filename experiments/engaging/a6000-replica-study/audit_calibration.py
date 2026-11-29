"""Check the calibration domain mix and overlap with the registered evaluation prompts."""

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path


def rows(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def normalized(row):
    return " ".join(unicodedata.normalize("NFKC", row["prompt"]).casefold().split())


def audit(manifests, sources):
    calibration = manifests / "quantcal.jsonl"
    tasks = rows(calibration)
    ids = [r["prompt_id"] for r in tasks]
    texts = {normalized(r) for r in tasks}
    if len(set(ids)) != 276 or len(ids) != 276 or len(texts) != 276:
        raise ValueError("Unexpected q276 calibration manifest")
    panels = {}
    for label in ("evaluation", "confirmation", "team-chat40", "team-ifeval"):
        file = manifests / (label + ".jsonl")
        records = rows(file)
        evaluation_ids = {r["prompt_id"] for r in records}
        if len(evaluation_ids) != len(records):
            raise ValueError(f"Repeated prompt in {label}")
        panels[label] = {
            "prompts": len(records),
            "manifest_sha256": digest(file),
            "overlapping_ids": len(set(ids) & evaluation_ids),
            "overlapping_normalized_prompts": len(
                texts & {normalized(r) for r in records}
            ),
        }
    models = {}
    for receipt, corpus in sources:
        identity = json.loads(receipt.read_text())["identity"]
        proof = identity["checkpoint_provenance"]
        plan = proof["plan"]
        sequences = rows(corpus)
        if (
            digest(corpus) != proof["calibration_file_sha256"]
            or ids != proof["calibration_prompt_ids"]
            or ids != [r["prompt_id"] for r in sequences]
        ):
            raise ValueError("Calibration token corpus differs from the device receipt")
        domains = {}
        for task, tokens in zip(tasks, sequences, strict=True):
            counts = domains.setdefault(task["dataset"], Counter())
            prompt = len(tokens["prompt_ids"])
            completion = len(tokens["completion_ids"])
            counts.update(
                sequences=1,
                prompt_tokens=prompt,
                completion_tokens=completion,
                tokens_up_to_cap=min(plan["max_seq_length"], prompt + completion),
                above_cap=int(prompt + completion > plan["max_seq_length"]),
            )
        if plan["source"] in models:
            raise ValueError("Expected a distinct model for each calibration receipt")
        models[plan["source"]] = {
            "job": identity["job"],
            "corpus_sha256": digest(corpus),
            "cap": plan["max_seq_length"],
            "domains": domains,
        }
    return {
        "calibration_manifest_sha256": digest(calibration),
        "models": models,
        "evaluation_panels": panels,
        "normalization": "Unicode NFKC, case-folding and whitespace folding.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--source",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("SMOKE_JSON", "TOKEN_CORPUS_JSONL"),
    )
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(audit(args.manifests, args.source), indent=2) + "\n"
    )
