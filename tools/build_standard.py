"""Build and lock standard_v1.jsonl (464 held-out prompts) and quantcal_eval128.jsonl (128 q276 prompts).

standard_v1.jsonl (464 prompts, split="evaluation", [0% in q276 calibration]):
  - 128 gsm8k     from data/manifests/evaluation.jsonl
  - 128 humaneval from data/manifests/evaluation.jsonl
  - 128 mbpp      from data/manifests/confirmation.jsonl (Engaging pinned split)
  -  80 chat      all 80 turn-1 MT-Bench prompts from hemingkx/Spec-Bench

quantcal_eval128.jsonl (128 prompts, split="evaluation", [100% in q276 calibration]):
  - 108 gsm8k + 20 humaneval deterministically sampled from data/manifests/quantcal.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re

from benchmarks.datasets import format_prompt
from steve.utils import read_jsonl, write_json, write_jsonl
from sglang_engine import CHECKPOINTS
from tools.build_untouched import (
    MAX_PROMPT_TOKENS,
    MT_CATEGORIES,
    SPECBENCH_REV,
    SPECBENCH_URL,
    TOKENIZER_REPO,
    TOKENIZER_REV,
    WARMUP_PROMPT,
    count_prompt_tokens,
    load_spec_bench_raw,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "data" / "manifests"
PANEL_LOCK_PATH = ROOT / "tools" / "engaging" / "panel-lock.json"

STANDARD_COUNTS = {
    "gsm8k": 128,
    "humaneval": 128,
    "mbpp": 128,
    "chat": 80,
}

QUANTCAL_EVAL_COUNTS = {
    "gsm8k": 108,
    "humaneval": 20,
}

HELD_OUT_TAG = "[0% in q276 calibration]"
IN_Q276_TAG = "[100% in q276 calibration]"


def normalize_text(text: str) -> str:
    """Whitespace-collapsed lowercase text preserving code operators and brackets."""
    return re.sub(r"\s+", " ", text.strip().lower())


def normalize_alnum(text: str) -> str:
    """Alphanumeric-only normalized text for prose/math collision checks."""
    return re.sub(r"\W+", " ", text.lower()).strip()


def mtbench_subsplit(rank: int) -> str:
    if rank < 2:
        return "regime16"
    if rank < 5:
        return "regime40_only"
    if rank < 9:
        return "untouched_v1"
    return "mtbench_rank9"


def select_mtbench_80(spec_bench_rows: list[dict]) -> list[dict]:
    """Select all 80 turn-1 MT-Bench prompts ordered round-robin across 8 categories."""
    ordered = sorted(spec_bench_rows, key=lambda r: r["question_id"])
    by_category: dict[str, list[dict]] = {}
    for row in ordered:
        by_category.setdefault(row["category"], []).append(row)

    for category in MT_CATEGORIES:
        bucket = by_category.get(category, [])
        if len(bucket) != 10:
            raise ValueError(f"Expected 10 MT-Bench rows for {category}, got {len(bucket)}")

    chat_rows: list[dict] = []
    for rank in range(10):
        for category in MT_CATEGORIES:
            item = by_category[category][rank]
            chat_rows.append({
                "prompt_id": f"chat/{item['question_id']}",
                "dataset": "chat",
                "split": "evaluation",
                "prompt": item["turns"][0],
                "category": category,
                "category_rank": rank,
                "subsplit": mtbench_subsplit(rank),
                "source": "spec_bench",
                "in_q276": False,
                "calibration_tag": HELD_OUT_TAG,
            })
    return chat_rows


def interleave_standard(by_dataset: dict[str, list[dict]]) -> list[dict]:
    """Interleave 16 balanced 29-prompt blocks (8 gsm8k, 8 humaneval, 8 mbpp, 5 chat)."""
    for ds, expected in STANDARD_COUNTS.items():
        actual = len(by_dataset.get(ds, []))
        if actual != expected:
            raise ValueError(f"Expected {expected} {ds} rows, got {actual}")
    rows: list[dict] = []
    for block in range(16):
        rows.extend(by_dataset["gsm8k"][block * 8 : (block + 1) * 8])
        rows.extend(by_dataset["humaneval"][block * 8 : (block + 1) * 8])
        rows.extend(by_dataset["mbpp"][block * 8 : (block + 1) * 8])
        rows.extend(by_dataset["chat"][block * 5 : (block + 1) * 5])
    return rows


def verify_standard_disjointness(
    standard_rows: list[dict],
    prior_splits: dict[str, list[dict]],
    warmup_prompt: str = WARMUP_PROMPT,
) -> dict[str, dict]:
    """Verify 0% ID and whitespace-normalized text overlap with q276 and calibration splits."""
    std_ids = {r["prompt_id"] for r in standard_rows}
    std_texts = {normalize_text(r["prompt"]) for r in standard_rows}
    if len(std_ids) != len(standard_rows):
        raise ValueError("Duplicate prompt_ids inside standard_v1")
    if len(std_texts) != len(standard_rows):
        raise ValueError("Duplicate normalized prompts inside standard_v1")
    if normalize_text(warmup_prompt) in std_texts or normalize_alnum(warmup_prompt) in {
        normalize_alnum(r["prompt"]) for r in standard_rows
    }:
        raise ValueError("Warmup prompt overlaps standard_v1")

    prose_alnum = {
        normalize_alnum(r["prompt"])
        for r in standard_rows
        if r["dataset"] in ("gsm8k", "mbpp", "chat")
    }

    report: dict[str, dict] = {}
    for split_name, rows in sorted(prior_splits.items()):
        prior_ids = {r["prompt_id"] for r in rows}
        prior_texts = {normalize_text(r["prompt"]) for r in rows}
        prior_alnum = {normalize_alnum(r["prompt"]) for r in rows}
        id_overlap = sorted(std_ids & prior_ids)
        text_overlap = sorted(std_texts & prior_texts)
        prose_alnum_overlap = sorted(prose_alnum & prior_alnum)
        if id_overlap:
            raise ValueError(f"ID overlap with {split_name}: {id_overlap[:5]}")
        if text_overlap:
            raise ValueError(f"Normalized-text overlap with {split_name}: {len(text_overlap)} rows")
        if prose_alnum_overlap:
            raise ValueError(
                f"Alphanumeric prose/math overlap with {split_name}: {len(prose_alnum_overlap)} rows"
            )
        report[split_name] = {
            "rows": len(rows),
            "id_overlap": 0,
            "text_overlap": 0,
            "prose_alnum_overlap": 0,
        }
    return report


def build_quantcal_eval128(quantcal_rows: list[dict]) -> list[dict]:
    """Deterministically build 128-prompt subset of quantcal.jsonl (108 gsm8k + 20 humaneval)."""
    gsm = sorted(
        (r for r in quantcal_rows if r["dataset"] == "gsm8k"),
        key=lambda r: r["prompt_id"],
    )
    he = sorted(
        (r for r in quantcal_rows if r["dataset"] == "humaneval"),
        key=lambda r: r["prompt_id"],
    )
    if len(gsm) < QUANTCAL_EVAL_COUNTS["gsm8k"] or len(he) != QUANTCAL_EVAL_COUNTS["humaneval"]:
        raise ValueError(
            f"Unexpected quantcal counts: gsm8k={len(gsm)}, humaneval={len(he)}"
        )
    random.Random("tinyml-quantcal-eval128-v1/gsm8k").shuffle(gsm)
    gsm_chosen = gsm[: QUANTCAL_EVAL_COUNTS["gsm8k"]]

    tagged_gsm = [
        {
            **r,
            "split": "evaluation",
            "source": "quantcal.jsonl",
            "in_q276": True,
            "calibration_tag": IN_Q276_TAG,
        }
        for r in gsm_chosen
    ]
    tagged_he = [
        {
            **r,
            "split": "evaluation",
            "source": "quantcal.jsonl",
            "in_q276": True,
            "calibration_tag": IN_Q276_TAG,
        }
        for r in he
    ]

    # Interleave across 20 blocks (16 blocks of 5 gsm8k + 1 humaneval, 4 blocks of 7 gsm8k + 1 humaneval).
    interleaved: list[dict] = []
    g_offset = 0
    for block in range(20):
        step = 5 if block < 16 else 7
        interleaved.extend(tagged_gsm[g_offset : g_offset + step])
        g_offset += step
        interleaved.append(tagged_he[block])

    q_ids = {r["prompt_id"] for r in quantcal_rows}
    q_texts = {normalize_text(r["prompt"]) for r in quantcal_rows}
    if len(interleaved) != 128:
        raise ValueError(f"Expected 128 quantcal_eval128 rows, got {len(interleaved)}")
    if not ({r["prompt_id"] for r in interleaved} <= q_ids):
        raise ValueError("quantcal_eval128 contains prompt_id outside quantcal.jsonl")
    if not ({normalize_text(r["prompt"]) for r in interleaved} <= q_texts):
        raise ValueError("quantcal_eval128 contains prompt text outside quantcal.jsonl")
    return interleaved


def ensure_engaging_manifests(manifests_dir: Path = MANIFESTS) -> dict[str, str]:
    needed = ("calibration", "evaluation", "quantcal", "confirmation")
    if any(not (manifests_dir / f"{name}.jsonl").exists() for name in needed):
        from tools import engaging_data

        engaging_data.main()
    panel_lock = json.loads(PANEL_LOCK_PATH.read_text())["panels"]
    shas = {}
    for name in needed:
        sha = hashlib.sha256((manifests_dir / f"{name}.jsonl").read_bytes()).hexdigest()
        if sha != panel_lock[name]:
            raise ValueError(f"Manifest {name}.jsonl SHA-256 mismatch vs panel-lock.json")
        shas[name] = sha
    return shas


def build_and_lock(
    *,
    standard_out: Path = MANIFESTS / "standard_v1.jsonl",
    standard_lock: Path = MANIFESTS / "standard_v1.lock.json",
    quantcal_out: Path = MANIFESTS / "quantcal_eval128.jsonl",
    quantcal_lock: Path = MANIFESTS / "quantcal_eval128.lock.json",
    force: bool = False,
) -> tuple[dict, dict]:
    from transformers import AutoTokenizer

    for path in (standard_out, quantcal_out):
        if path.exists() and not force:
            raise FileExistsError(f"{path} already exists; pass --force to rebuild")

    panel_shas = ensure_engaging_manifests(MANIFESTS)
    spec_raw, spec_sha = load_spec_bench_raw()

    eval_rows = read_jsonl(MANIFESTS / "evaluation.jsonl")
    conf_rows = read_jsonl(MANIFESTS / "confirmation.jsonl")
    q276_rows = read_jsonl(MANIFESTS / "quantcal.jsonl")
    cal_rows = read_jsonl(MANIFESTS / "calibration.jsonl")

    gsm8k_rows = [
        {
            **r,
            "split": "evaluation",
            "source": "evaluation.jsonl",
            "in_q276": False,
            "calibration_tag": HELD_OUT_TAG,
        }
        for r in eval_rows
        if r["dataset"] == "gsm8k"
    ]
    humaneval_rows = [
        {
            **r,
            "split": "evaluation",
            "source": "evaluation.jsonl",
            "in_q276": False,
            "calibration_tag": HELD_OUT_TAG,
        }
        for r in eval_rows
        if r["dataset"] == "humaneval"
    ]
    mbpp_rows = [
        {
            **r,
            "split": "evaluation",
            "source": "confirmation.jsonl",
            "in_q276": False,
            "calibration_tag": HELD_OUT_TAG,
        }
        for r in conf_rows
        if r["dataset"] == "mbpp"
    ]
    chat_rows = select_mtbench_80(spec_raw)

    standard_rows = interleave_standard({
        "gsm8k": gsm8k_rows,
        "humaneval": humaneval_rows,
        "mbpp": mbpp_rows,
        "chat": chat_rows,
    })

    overlap_report = verify_standard_disjointness(
        standard_rows,
        {
            "quantcal_q276": q276_rows,
            "calibration": cal_rows,
        },
        WARMUP_PROMPT,
    )

    quantcal_eval_rows = build_quantcal_eval128(q276_rows)
    # Cross-verify 0% overlap between standard_v1 and quantcal_eval128 (and untouched_v1 vs quantcal_eval128).
    verify_standard_disjointness(standard_rows, {"quantcal_eval128": quantcal_eval_rows}, WARMUP_PROMPT)
    if (MANIFESTS / "untouched_v1.jsonl").exists():
        untouched_rows = read_jsonl(MANIFESTS / "untouched_v1.jsonl")
        if {r["prompt_id"] for r in untouched_rows} & {r["prompt_id"] for r in quantcal_eval_rows}:
            raise ValueError("untouched_v1 overlaps quantcal_eval128")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REV)

    def _length_summary(rows: list[dict], datasets: tuple[str, ...]) -> dict[str, dict]:
        lengths = {r["prompt_id"]: count_prompt_tokens(tokenizer, r) for r in rows}
        bad = [pid for pid, n in lengths.items() if n >= MAX_PROMPT_TOKENS]
        if bad:
            raise ValueError(f"Prompts exceed {MAX_PROMPT_TOKENS} tokens: {bad[:5]}")
        stats = {}
        for ds in datasets:
            vals = sorted(lengths[r["prompt_id"]] for r in rows if r["dataset"] == ds)
            stats[ds] = {
                "count": len(vals),
                "min": vals[0],
                "median": vals[len(vals) // 2],
                "max": vals[-1],
            }
        return stats

    std_lengths = _length_summary(standard_rows, tuple(STANDARD_COUNTS))
    qcal_lengths = _length_summary(quantcal_eval_rows, tuple(QUANTCAL_EVAL_COUNTS))

    for p in (standard_out, standard_lock, quantcal_out, quantcal_lock):
        if force and p.exists():
            p.unlink()

    write_jsonl(standard_out, standard_rows)
    write_jsonl(quantcal_out, quantcal_eval_rows)

    std_sha = hashlib.sha256(standard_out.read_bytes()).hexdigest()
    qcal_sha = hashlib.sha256(quantcal_out.read_bytes()).hexdigest()

    subsplit_counts: dict[str, int] = {}
    for r in chat_rows:
        subsplit_counts[r["subsplit"]] = subsplit_counts.get(r["subsplit"], 0) + 1

    std_lock_obj = {
        "manifest": standard_out.name,
        "manifest_sha256": std_sha,
        "total_prompts": len(standard_rows),
        "calibration_tag": HELD_OUT_TAG,
        "in_q276": False,
        "counts": dict(STANDARD_COUNTS),
        "chat_mtbench_subsplits": subsplit_counts,
        "max_prompt_tokens_gate": MAX_PROMPT_TOKENS,
        "tokenizer": {"repo": TOKENIZER_REPO, "revision": TOKENIZER_REV},
        "sources": {
            "evaluation.jsonl": {"sha256": panel_shas["evaluation"]},
            "confirmation.jsonl": {"sha256": panel_shas["confirmation"]},
            "quantcal.jsonl": {"sha256": panel_shas["quantcal"]},
            "spec_bench": {"url": SPECBENCH_URL, "revision": SPECBENCH_REV, "sha256": spec_sha},
        },
        "prompt_token_lengths": std_lengths,
        "overlap_verification": overlap_report,
        "notes": (
            "0% ID and whitespace-normalized text overlap with quantcal.jsonl (q276) and calibration.jsonl; "
            "HumanEval/61 ('()') in evaluation.jsonl and HumanEval/56 ('<>') in quantcal.jsonl are distinct "
            "OpenAI HumanEval tasks differing only in bracket characters."
        ),
        "warmup_prompt": WARMUP_PROMPT,
    }

    qcal_lock_obj = {
        "manifest": quantcal_out.name,
        "manifest_sha256": qcal_sha,
        "total_prompts": len(quantcal_eval_rows),
        "calibration_tag": IN_Q276_TAG,
        "in_q276": True,
        "counts": dict(QUANTCAL_EVAL_COUNTS),
        "selection_seed": "tinyml-quantcal-eval128-v1/gsm8k",
        "max_prompt_tokens_gate": MAX_PROMPT_TOKENS,
        "tokenizer": {"repo": TOKENIZER_REPO, "revision": TOKENIZER_REV},
        "sources": {
            "quantcal.jsonl": {"sha256": panel_shas["quantcal"]},
        },
        "prompt_token_lengths": qcal_lengths,
    }

    write_json(standard_lock, std_lock_obj)
    write_json(quantcal_lock, qcal_lock_obj)
    return std_lock_obj, qcal_lock_obj


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--standard-out", type=Path, default=MANIFESTS / "standard_v1.jsonl")
    parser.add_argument("--standard-lock", type=Path, default=MANIFESTS / "standard_v1.lock.json")
    parser.add_argument("--quantcal-out", type=Path, default=MANIFESTS / "quantcal_eval128.jsonl")
    parser.add_argument("--quantcal-lock", type=Path, default=MANIFESTS / "quantcal_eval128.lock.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    std_lock, qcal_lock = build_and_lock(
        standard_out=args.standard_out,
        standard_lock=args.standard_lock,
        quantcal_out=args.quantcal_out,
        quantcal_lock=args.quantcal_lock,
        force=args.force,
    )
    print(
        f"Locked {std_lock['total_prompts']} prompts -> {args.standard_out.name} "
        f"(sha256={std_lock['manifest_sha256']})"
    )
    print(json.dumps(std_lock["prompt_token_lengths"], indent=2))
    print(
        f"Locked {qcal_lock['total_prompts']} prompts -> {args.quantcal_out.name} "
        f"(sha256={qcal_lock['manifest_sha256']})"
    )
    print(json.dumps(qcal_lock["prompt_token_lengths"], indent=2))


if __name__ == "__main__":
    main()
