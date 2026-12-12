"""Build and lock the untouched_v1 multi-benchmark evaluation manifest (320 prompts).

Sources (pinned immutable commits):
  - 128 svamp        ChilleD/SVAMP test split (exact numeric `#### <number>` grading)
  - 128 bigcodebench bigcode/bigcodebench v0.1.4 Complete split, stdlib-only subset,
                     pre-verified canonical pass in Modal's isolated CPU grader
  -  32 chat         hemingkx/Spec-Bench MT-Bench unseen ranks 5-8 per category (8 x 4)
  -  32 translation  hemingkx/Spec-Bench translation unseen ranks 40-71

Zero overlap is verified against calibration, evaluation, quantcal, quantcal2,
confirmation, extension, regime, regime40, and the disjoint warmup prompt.
"""

from __future__ import annotations

import argparse
import ast
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import urllib.request

from benchmarks.datasets import format_prompt, numeric_answer
from steve.utils import read_jsonl, write_json, write_jsonl
from sglang_engine import CHECKPOINTS

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "data" / "manifests"
RAW = ROOT / "data" / "raw"

SVAMP_REPO = "ChilleD/SVAMP"
SVAMP_REV = "5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef"

BIGCODEBENCH_REPO = "bigcode/bigcodebench"
BIGCODEBENCH_REV = "b74c0d0bf70d2c0bc459be537895cca163007f1a"
BIGCODEBENCH_PARQUET = "data/v0.1.4-00000-of-00001.parquet"

SPECBENCH_REV = "fd2c1cd7d2201ef71db4c5f4e455008f017967bf"
SPECBENCH_URL = (
    f"https://raw.githubusercontent.com/hemingkx/Spec-Bench/{SPECBENCH_REV}"
    "/data/spec_bench/question.jsonl"
)
SPECBENCH_SHA256 = "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04"

TOKENIZER_REPO = "Qwen/Qwen3-8B"
TOKENIZER_REV = CHECKPOINTS[TOKENIZER_REPO]
MAX_PROMPT_TOKENS = 680

WARMUP_PROMPT = "Write a short paragraph explaining how dew forms on grass."
MT_CATEGORIES = (
    "writing",
    "roleplay",
    "reasoning",
    "math",
    "coding",
    "extraction",
    "stem",
    "humanities",
)

# Stdlib modules that touch network, GUIs, subprocesses, signals, or OS/thread flakiness.
RISKY_STDLIB_MODULES = frozenset({
    "asyncio",
    "concurrent",
    "ctypes",
    "curses",
    "fcntl",
    "ftplib",
    "http",
    "imaplib",
    "multiprocessing",
    "poplib",
    "pty",
    "signal",
    "smtplib",
    "socket",
    "ssl",
    "subprocess",
    "telnetlib",
    "threading",
    "tkinter",
    "turtle",
    "urllib",
    "webbrowser",
    "xmlrpc",
})

TARGET_COUNTS = {
    "svamp": 128,
    "bigcodebench": 128,
    "chat": 32,
    "translation": 32,
}


def normalize_text(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def format_svamp_answer(value) -> str:
    """Normalize a numeric SVAMP answer into the repository's `#### <number>` contract."""
    try:
        dec = Decimal(str(value).strip())
    except InvalidOperation as error:
        raise ValueError(f"Non-numeric SVAMP answer: {value!r}") from error
    if dec == dec.to_integral_value():
        formatted = f"#### {int(dec)}"
    else:
        formatted = f"#### {format(dec.normalize(), 'f')}"
    if numeric_answer(formatted) is None:
        raise ValueError(f"Formatted SVAMP answer failed numeric_answer: {formatted!r}")
    return formatted


def build_svamp_row(raw: dict) -> dict:
    body = str(raw["Body"]).strip()
    question = str(raw["Question"]).strip()
    prompt = f"{body} {question}"
    return {
        "prompt_id": f"svamp/{raw['ID']}",
        "dataset": "svamp",
        "split": "evaluation",
        "prompt": prompt,
        "answer": format_svamp_answer(raw["Answer"]),
        "source": SVAMP_REPO,
    }


def parse_libs(libs) -> list[str]:
    if isinstance(libs, str):
        parsed = ast.literal_eval(libs)
    else:
        parsed = list(libs)
    return [str(item).strip() for item in parsed if str(item).strip()]


def imported_top_modules(code: str) -> set[str] | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def wrap_bigcodebench_test(test_code: str, entry_point: str) -> str:
    """Wrap a BigCodeBench unittest.TestCase block in `def check(candidate):`."""
    adapter = f"""
def check(candidate):
    import io
    import unittest

    globals()[{entry_point!r}] = candidate
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite()
    for obj in list(globals().values()):
        if isinstance(obj, type) and issubclass(obj, unittest.TestCase) and obj is not unittest.TestCase:
            suite.addTests(loader.loadTestsFromTestCase(obj))
    if suite.countTestCases() == 0:
        raise AssertionError("No unittest.TestCase cases discovered")
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
    if result.testsRun == 0 or not result.wasSuccessful():
        details = "\\n".join(tb for _, tb in result.failures + result.errors)
        raise AssertionError(details or stream.getvalue() or "unittest failed")
"""
    return test_code.rstrip() + "\n" + adapter


def is_stdlib_bigcodebench(raw: dict) -> bool:
    """Keep only pure-stdlib, deterministic, syntactically clean Complete-split tasks."""
    stdlib = sys.stdlib_module_names
    prompt = raw.get("complete_prompt") or ""
    solution = raw.get("canonical_solution") or ""
    test_code = raw.get("test") or ""
    entry_point = raw.get("entry_point") or ""
    if not (prompt and solution and test_code and entry_point):
        return False
    if "unittest.main" in test_code or "__main__" in test_code:
        return False
    try:
        libs = {name.split(".")[0] for name in parse_libs(raw.get("libs", []))}
    except (SyntaxError, ValueError):
        return False
    if not libs <= stdlib or libs & RISKY_STDLIB_MODULES:
        return False
    code_imports = imported_top_modules(prompt + solution)
    test_imports = imported_top_modules(test_code)
    if code_imports is None or test_imports is None:
        return False
    all_imports = libs | code_imports | test_imports
    if not all_imports <= stdlib or all_imports & RISKY_STDLIB_MODULES:
        return False
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return False
    has_testcase = any(isinstance(node, ast.ClassDef) for node in tree.body)
    if not has_testcase:
        return False
    wrapped = wrap_bigcodebench_test(test_code, entry_point)
    try:
        ast.parse(prompt + solution + "\n\n" + wrapped)
    except SyntaxError:
        return False
    return True


def build_bigcodebench_row(raw: dict) -> tuple[dict, str]:
    row = {
        "prompt_id": str(raw["task_id"]),
        "dataset": "bigcodebench",
        "split": "evaluation",
        "prompt": str(raw["complete_prompt"]),
        "entry_point": str(raw["entry_point"]),
        "test": wrap_bigcodebench_test(str(raw["test"]), str(raw["entry_point"])),
        "libs": parse_libs(raw.get("libs", [])),
        "source": BIGCODEBENCH_REPO,
    }
    return row, str(raw["canonical_solution"])


def select_spec_bench(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Select Spec-Bench unseen ranks: MT-Bench chat ranks 5-8 (32) and translation 40-71 (32)."""
    ordered = sorted(rows, key=lambda r: r["question_id"])
    by_category: dict[str, list[dict]] = {}
    for row in ordered:
        by_category.setdefault(row["category"], []).append(row)

    chat = []
    for category in MT_CATEGORIES:
        bucket = by_category.get(category, [])
        if len(bucket) < 9:
            raise ValueError(f"Spec-Bench category {category} has fewer than 9 rows")
        for item in bucket[5:9]:
            chat.append({
                "prompt_id": f"chat/{item['question_id']}",
                "dataset": "chat",
                "split": "evaluation",
                "prompt": item["turns"][0],
                "category": item["category"],
                "source": "spec_bench",
            })

    trans_bucket = by_category.get("translation", [])
    if len(trans_bucket) < 72:
        raise ValueError("Spec-Bench translation has fewer than 72 rows")
    translation = [
        {
            "prompt_id": f"translation/{item['question_id']}",
            "dataset": "translation",
            "split": "evaluation",
            "prompt": item["turns"][0],
            "category": "translation",
            "source": "spec_bench",
        }
        for item in trans_bucket[40:72]
    ]
    return chat, translation


def deterministic_select(pool: list[dict], count: int, seed_label: str) -> list[dict]:
    """Deterministically deduplicate by normalized text, shuffle, and take `count` rows."""
    ordered = sorted(pool, key=lambda r: r["prompt_id"])
    unique: list[dict] = []
    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    for row in ordered:
        pid = row["prompt_id"]
        norm = normalize_text(row["prompt"])
        if pid in seen_ids or norm in seen_text:
            continue
        seen_ids.add(pid)
        seen_text.add(norm)
        unique.append(row)
    random.Random(seed_label).shuffle(unique)
    if len(unique) < count:
        raise ValueError(f"{seed_label}: need {count} unique rows, found {len(unique)}")
    return unique[:count]


def interleave_corpus(by_dataset: dict[str, list[dict]]) -> list[dict]:
    """Interleave 32 balanced 10-prompt blocks (4 svamp, 4 bigcodebench, 1 chat, 1 translation)."""
    for name, expected in TARGET_COUNTS.items():
        if len(by_dataset.get(name, [])) != expected:
            raise ValueError(f"Expected {expected} {name} rows, got {len(by_dataset.get(name, []))}")
    rows: list[dict] = []
    for block in range(32):
        rows.extend(by_dataset["svamp"][block * 4 : (block + 1) * 4])
        rows.extend(by_dataset["bigcodebench"][block * 4 : (block + 1) * 4])
        rows.append(by_dataset["chat"][block])
        rows.append(by_dataset["translation"][block])
    return rows


def verify_zero_overlap(
    chosen: list[dict],
    prior_splits: dict[str, list[dict]],
    warmup_prompt: str = WARMUP_PROMPT,
) -> dict[str, dict]:
    """Assert 0% ID and normalized-text overlap against every prior split and warmup."""
    chosen_ids = {row["prompt_id"] for row in chosen}
    chosen_texts = {normalize_text(row["prompt"]) for row in chosen}
    if len(chosen_ids) != len(chosen):
        raise ValueError("Duplicate prompt_ids inside untouched corpus")
    if len(chosen_texts) != len(chosen):
        raise ValueError("Duplicate normalized prompts inside untouched corpus")
    if normalize_text(warmup_prompt) in chosen_texts:
        raise ValueError("Warmup prompt overlaps untouched corpus")

    report: dict[str, dict] = {}
    for split_name, rows in sorted(prior_splits.items()):
        prior_ids = {row["prompt_id"] for row in rows}
        prior_texts = {normalize_text(row["prompt"]) for row in rows}
        id_overlap = sorted(chosen_ids & prior_ids)
        text_overlap = sorted(chosen_texts & prior_texts)
        if id_overlap:
            raise ValueError(f"ID overlap with {split_name}: {id_overlap[:5]}")
        if text_overlap:
            raise ValueError(f"Text overlap with {split_name}: {len(text_overlap)} rows")
        report[split_name] = {
            "rows": len(rows),
            "id_overlap": 0,
            "text_overlap": 0,
        }
    return report


def load_spec_bench_raw() -> tuple[list[dict], str]:
    RAW.mkdir(parents=True, exist_ok=True)
    cached = RAW / "spec_bench_question.jsonl"
    if cached.exists():
        blob = cached.read_bytes()
    else:
        blob = urllib.request.urlopen(SPECBENCH_URL, timeout=60).read()
        cached.write_bytes(blob)
    sha = hashlib.sha256(blob).hexdigest()
    if sha != SPECBENCH_SHA256:
        raise ValueError(f"Spec-Bench SHA-256 mismatch: {sha} != {SPECBENCH_SHA256}")
    return [json.loads(line) for line in blob.decode().splitlines() if line.strip()], sha


def load_svamp_raw() -> tuple[list[dict], str]:
    from huggingface_hub import hf_hub_download

    test_path = Path(
        hf_hub_download(SVAMP_REPO, "test.json", repo_type="dataset", revision=SVAMP_REV)
    )
    rows = json.loads(test_path.read_text())
    sha = hashlib.sha256(test_path.read_bytes()).hexdigest()
    return rows, sha


def load_bigcodebench_raw() -> tuple[list[dict], str]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    parquet_path = Path(
        hf_hub_download(
            BIGCODEBENCH_REPO,
            BIGCODEBENCH_PARQUET,
            repo_type="dataset",
            revision=BIGCODEBENCH_REV,
        )
    )
    sha = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    return pq.read_table(parquet_path).to_pylist(), sha


def reconstruct_prior_splits(spec_bench_raw: list[dict]) -> dict[str, list[dict]]:
    """Load/reconstruct all prior Modal and cluster splits for strict 0% overlap checks."""
    from tools import engaging_data
    from tools.engaging import quality_extension

    engaging_data.main()
    prior: dict[str, list[dict]] = {}
    for name in ("calibration", "evaluation", "quantcal", "quantcal2", "confirmation"):
        prior[name] = read_jsonl(MANIFESTS / f"{name}.jsonl")

    # Extension split (remaining unseen GSM8K + MBPP beyond confirmation).
    ext_math, ext_code = quality_extension.candidates()
    prior["extension"] = ext_math + [problem for problem, _ in ext_code]

    # Spec-Bench regime (16/cat) and regime40 (40/cat) splits.
    ordered = sorted(spec_bench_raw, key=lambda r: r["question_id"])
    by_cat: dict[str, list[dict]] = {}
    for row in ordered:
        by_cat.setdefault(row["category"], []).append(row)
    long_suffix = "\n\nWrite a thorough, detailed response of at least 1,000 words."

    for label, per, include_longform in (("regime", 16, True), ("regime40", 40, False)):
        share = per // len(MT_CATEGORIES)
        rows = [
            {"prompt_id": f"chat/{r['question_id']}", "prompt": r["turns"][0]}
            for category in MT_CATEGORIES
            for r in by_cat[category][:share]
        ]
        for category in ("translation", "summarization", "qa", "rag"):
            rows.extend(
                {"prompt_id": f"{category}/{r['question_id']}", "prompt": r["turns"][0]}
                for r in by_cat[category][:per]
            )
        if include_longform:
            long_src = (
                by_cat["writing"][: per // 2]
                + by_cat["humanities"][: per // 4]
                + by_cat["stem"][: per // 4]
            )
            rows.extend(
                {
                    "prompt_id": f"longform/{r['question_id']}",
                    "prompt": r["turns"][0] + long_suffix,
                }
                for r in long_src
            )
        prior[label] = rows
    return prior


def gate_bigcodebench_canonical_modal(
    candidates: list[tuple[dict, str]],
) -> tuple[list[dict], list[str]]:
    """Run every candidate BigCodeBench canonical solution in Modal's isolated CPU grader."""
    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        export_dir = tmp_path / "canonical_export"
        export_dir.mkdir()
        samples = [
            {
                "task_id": row["prompt_id"],
                "completion": solution,
                "experiment_id": "canonical_gate",
            }
            for row, solution in candidates
        ]
        problems = [
            {
                "task_id": row["prompt_id"],
                "prompt": row["prompt"],
                "entry_point": row["entry_point"],
                "test": row["test"],
                "canonical_solution": "",
            }
            for row, _ in candidates
        ]
        write_jsonl(export_dir / "samples.jsonl", samples)
        write_jsonl(export_dir / "problems.jsonl", problems)
        grades_path = tmp_path / "grades.jsonl"
        subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "modal",
                "run",
                "--env",
                "main",
                "scripts/modal_b200.py::grade_humaneval",
                "--export",
                str(export_dir),
                "--output",
                str(grades_path),
            ],
            cwd=ROOT,
            check=True,
        )
        grades = {row["task_id"]: row for row in read_jsonl(grades_path)}
    passed: list[dict] = []
    failed: list[str] = []
    for row, _ in candidates:
        pid = row["prompt_id"]
        if grades.get(pid, {}).get("passed") is True:
            passed.append(row)
        else:
            failed.append(pid)
    return passed, failed


def count_prompt_tokens(tokenizer, row: dict) -> int:
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": format_prompt(row)}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return len(ids)


def build_and_lock(
    *,
    output: Path = MANIFESTS / "untouched_v1.jsonl",
    lock_path: Path = MANIFESTS / "untouched_v1.lock.json",
    force: bool = False,
) -> dict:
    from transformers import AutoTokenizer

    if output.exists() and not force:
        raise FileExistsError(f"{output} already exists; pass --force to rebuild")

    spec_raw, spec_sha = load_spec_bench_raw()
    svamp_raw, svamp_sha = load_svamp_raw()
    bcb_raw, bcb_sha = load_bigcodebench_raw()
    prior_splits = reconstruct_prior_splits(spec_raw)

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REV)

    # 1. SVAMP (test split, < MAX_PROMPT_TOKENS)
    svamp_candidates = []
    for raw in svamp_raw:
        row = build_svamp_row(raw)
        if count_prompt_tokens(tokenizer, row) < MAX_PROMPT_TOKENS:
            svamp_candidates.append(row)
    svamp_selected = deterministic_select(
        svamp_candidates, TARGET_COUNTS["svamp"], "tinyml-untouched-v1/svamp"
    )

    # 2. BigCodeBench v0.1.4 Complete split (strict stdlib + < MAX_PROMPT_TOKENS + Modal canonical gate)
    bcb_candidates: list[tuple[dict, str]] = []
    for raw in bcb_raw:
        if not is_stdlib_bigcodebench(raw):
            continue
        row, solution = build_bigcodebench_row(raw)
        if count_prompt_tokens(tokenizer, row) < MAX_PROMPT_TOKENS:
            bcb_candidates.append((row, solution))
    bcb_candidates.sort(key=lambda pair: pair[0]["prompt_id"])
    bcb_passing, bcb_failed = gate_bigcodebench_canonical_modal(bcb_candidates)
    bcb_selected = deterministic_select(
        bcb_passing, TARGET_COUNTS["bigcodebench"], "tinyml-untouched-v1/bigcodebench"
    )

    # 3. Spec-Bench unseen ranks (chat 5-8, translation 40-71)
    chat_selected, trans_selected = select_spec_bench(spec_raw)
    for row in chat_selected + trans_selected:
        tok_len = count_prompt_tokens(tokenizer, row)
        if tok_len >= MAX_PROMPT_TOKENS:
            raise ValueError(f"{row['prompt_id']} exceeds {MAX_PROMPT_TOKENS} tokens ({tok_len})")

    chosen = interleave_corpus({
        "svamp": svamp_selected,
        "bigcodebench": bcb_selected,
        "chat": chat_selected,
        "translation": trans_selected,
    })
    overlap_report = verify_zero_overlap(chosen, prior_splits, WARMUP_PROMPT)

    # Compute exact prompt token length summary per dataset.
    token_lengths = {row["prompt_id"]: count_prompt_tokens(tokenizer, row) for row in chosen}
    length_stats = {}
    for dataset in TARGET_COUNTS:
        vals = sorted(token_lengths[r["prompt_id"]] for r in chosen if r["dataset"] == dataset)
        length_stats[dataset] = {
            "count": len(vals),
            "min": vals[0],
            "median": vals[len(vals) // 2],
            "max": vals[-1],
        }

    if force:
        if output.exists():
            output.unlink()
        if lock_path.exists():
            lock_path.unlink()
    write_jsonl(output, chosen)
    manifest_sha = hashlib.sha256(output.read_bytes()).hexdigest()

    lock = {
        "manifest": str(output.relative_to(ROOT)),
        "manifest_sha256": manifest_sha,
        "total_prompts": len(chosen),
        "counts": dict(TARGET_COUNTS),
        "max_prompt_tokens_gate": MAX_PROMPT_TOKENS,
        "tokenizer": {"repo": TOKENIZER_REPO, "revision": TOKENIZER_REV},
        "sources": {
            "svamp": {"repo": SVAMP_REPO, "revision": SVAMP_REV, "file": "test.json", "sha256": svamp_sha},
            "bigcodebench": {
                "repo": BIGCODEBENCH_REPO,
                "revision": BIGCODEBENCH_REV,
                "file": BIGCODEBENCH_PARQUET,
                "sha256": bcb_sha,
            },
            "spec_bench": {
                "url": SPECBENCH_URL,
                "revision": SPECBENCH_REV,
                "sha256": spec_sha,
            },
        },
        "bigcodebench_canonical_gate": {
            "eligible_candidates": len(bcb_candidates),
            "canonical_passed": len(bcb_passing),
            "canonical_failed": len(bcb_failed),
            "failed_task_ids": bcb_failed,
            "selected_passed": len(bcb_selected),
            "selected_total": TARGET_COUNTS["bigcodebench"],
        },
        "prompt_token_lengths": length_stats,
        "overlap_verification": overlap_report,
        "warmup_prompt": WARMUP_PROMPT,
    }
    write_json(lock_path, lock)
    return lock


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=MANIFESTS / "untouched_v1.jsonl")
    parser.add_argument("--lock", type=Path, default=MANIFESTS / "untouched_v1.lock.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    lock = build_and_lock(output=args.output, lock_path=args.lock, force=args.force)
    print(
        f"Locked {lock['total_prompts']} prompts -> {args.output} "
        f"(sha256={lock['manifest_sha256']})"
    )
    print(json.dumps(lock["bigcodebench_canonical_gate"], indent=2))
    print(json.dumps(lock["prompt_token_lengths"], indent=2))


if __name__ == "__main__":
    main()
