"""Modal-native Experiment #2 orchestrator for single-GPU Table 1 (B=1) and Table 2 (B=1,2,4).

Subcommands:
    python -m sglang_engine.exp2_runner table1 --study experiments/studies/study.exp2.l40s.toml \
        --manifest data/manifests/untouched_v1.jsonl --output runs/exp2_table1 [--smoke-only]
    python -m sglang_engine.exp2_runner batch --study experiments/studies/study.exp2.l40s.toml \
        --manifest data/manifests/untouched_v1.jsonl --output runs/exp2_table2_batch [--smoke-only]

Each arm runs in a fresh child subprocess inside the same GPU container so that
`Engine.shutdown()` cannot kill sibling arms, GPU VRAM and `TINYML_HIER_*` env vars
reset completely between arms, and every arm is measured on the exact same physical GPU.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
from time import perf_counter, sleep
from uuid import uuid4

from steve.config import Experiment, Schedule, Trial, generation_budget, load_study
from benchmarks.datasets import format_prompt, grade
from steve.utils import read_jsonl, write_json, write_jsonl
from sglang_engine import launch
from sglang_engine.client import fill_request, parse_fill
from sglang_engine.runtime import MODE_ENGINES, RESOLVED_KEYS, SGLangRuntime
from tools.analyze import validate_trace_decision

MODEL = "qwen3_8b"
WARMUP_PROMPT = "Write a short paragraph explaining how dew forms on grass."
WARMUP_MAX_NEW_TOKENS = 64
QUANTSPEC_DRAFT_MODEL = "checkpoints/sglang/qwen3_8b-replica-nvfp4-a16-q276-rebuilt"

HIER_EARLY_RISK_ENV = {
    "TINYML_HIER_MARGIN": "0.5",
    "TINYML_HIER_RISK_CAP": "0.5",
    "TINYML_HIER_RISK_MIN_TOKENS": "8",
}

BATCH_COUNTS = {
    "svamp": 64,
    "bigcodebench": 64,
    "chat": 32,
    "translation": 32,
}

BATCH_DATASETS = ("svamp", "bigcodebench", "chat", "translation")

STANDARD_BATCH_COUNTS = {
    "gsm8k": 64,
    "humaneval": 64,
    "mbpp": 64,
    "chat": 64,
}

STANDARD_BATCH_DATASETS = ("gsm8k", "humaneval", "mbpp", "chat")


def _write_json_overwrite(path: Path, value) -> None:
    if path.exists():
        path.unlink()
    write_json(path, value)


def _write_jsonl_overwrite(path: Path, rows) -> None:
    if path.exists():
        path.unlink()
    write_jsonl(path, rows)


def delta_tag(delta: float) -> str:
    if delta == 0.0:
        return "0"
    if abs(delta - 0.0001) < 1e-9:
        return "ties"
    if abs(delta - 0.5) < 1e-9:
        return "05"
    if abs(delta - 1.0) < 1e-9:
        return "1"
    return f"{delta:g}".replace(".", "")


@dataclass(frozen=True)
class ArmConfig:
    name: str
    mode: str
    head_precision: str | None
    replica_precision: str | None
    hier_mode: str  # "off" | "draft-w8" | "hier"
    delta: float = 0.0
    block_size: int = 16
    buffer_cap: int = 48
    early_risk: bool = False
    shared_prefill: bool = False
    fixed_rounds: int | None = None
    disable_overlap: bool = False
    context_length: int | None = None
    max_total_tokens: int | None = None
    batch_size: int = 1
    standalone_gamma: int | None = None
    standalone_draft_model: str | None = None


def table1_arms() -> dict[str, ArmConfig]:
    """All 12 Table 1 arms (B = 1) covering BF16, Stock/Tuned/Lossy DFlash, QuantSpec, Unchecked 4-bit, and Ours."""
    arms = (
        ArmConfig(
            name="bf16",
            mode="bf16_ar",
            head_precision=None,
            replica_precision=None,
            hier_mode="off",
        ),
        ArmConfig(
            name="direct_stock_d0",
            mode="direct",
            head_precision="bf16",
            replica_precision=None,
            hier_mode="off",
            delta=0.0,
        ),
        ArmConfig(
            name="direct_d0",
            mode="direct",
            head_precision="int8",
            replica_precision=None,
            hier_mode="draft-w8",
            delta=0.0,
        ),
        ArmConfig(
            name="direct_ties",
            mode="direct",
            head_precision="int8",
            replica_precision=None,
            hier_mode="draft-w8",
            delta=0.0001,
        ),
        ArmConfig(
            name="direct_d05",
            mode="direct",
            head_precision="int8",
            replica_precision=None,
            hier_mode="draft-w8",
            delta=0.5,
        ),
        ArmConfig(
            name="direct_d1",
            mode="direct",
            head_precision="int8",
            replica_precision=None,
            hier_mode="draft-w8",
            delta=1.0,
        ),
        ArmConfig(
            name="quantspec_g8",
            mode="bf16_ar",
            head_precision=None,
            replica_precision=None,
            hier_mode="off",
            standalone_gamma=8,
            standalone_draft_model=QUANTSPEC_DRAFT_MODEL,
        ),
        ArmConfig(
            name="replica_dflash",
            mode="head_to_replica",
            head_precision="int4",
            replica_precision="nvfp4",
            hier_mode="off",
        ),
        ArmConfig(
            name="hier_d0",
            mode="head_to_replica",
            head_precision="int4",
            replica_precision="nvfp4",
            hier_mode="hier",
            delta=0.0,
            buffer_cap=48,
            early_risk=True,
            shared_prefill=True,
            disable_overlap=True,
            context_length=1280,
        ),
        ArmConfig(
            name="hier_ties",
            mode="head_to_replica",
            head_precision="int4",
            replica_precision="nvfp4",
            hier_mode="hier",
            delta=0.0001,
            buffer_cap=48,
            early_risk=True,
            shared_prefill=True,
            disable_overlap=True,
            context_length=1280,
        ),
        ArmConfig(
            name="hier_d05",
            mode="head_to_replica",
            head_precision="int4",
            replica_precision="nvfp4",
            hier_mode="hier",
            delta=0.5,
            buffer_cap=64,
            early_risk=False,
            shared_prefill=True,
            disable_overlap=True,
            context_length=1280,
        ),
        ArmConfig(
            name="hier_d1",
            mode="head_to_replica",
            head_precision="int4",
            replica_precision="nvfp4",
            hier_mode="hier",
            delta=1.0,
            buffer_cap=64,
            early_risk=False,
            shared_prefill=True,
            disable_overlap=True,
            context_length=1280,
        ),
    )
    return {arm.name: arm for arm in arms}


SWEEPS = ("slack-low", "slack-high", "buffer-exact", "buffer-risk", "buffer-lossy", "precision")


def sweep_arms(sweep: str) -> dict[str, ArmConfig]:
    """Run each block with its own BF16 and matched DFlash controls."""
    base = table1_arms()
    arms = [base["bf16"]]
    if sweep in ("slack-low", "slack-high"):
        grid = (0, 0.0001, 0.1, 0.25, 0.5) if sweep == "slack-low" else (0.75, 1, 1.5, 2, 3)
        for delta in grid:
            tag = delta_tag(delta)
            arms.append(replace(base["direct_d0"], name=f"direct_d{tag}", delta=delta))
            arms.append(replace(base["hier_d1"], name=f"hier_k64_d{tag}", delta=delta))
    elif sweep in ("buffer-exact", "buffer-risk", "buffer-lossy"):
        tag = "1" if sweep == "buffer-lossy" else "0"
        arms.append(base[f"direct_d{tag}"])
        for cap in (16, 32, 48, 64, 96, 128):
            arms.append(replace(base[f"hier_d{tag}"], name=f"hier_k{cap}_d{tag}",
                                buffer_cap=cap, early_risk=sweep == "buffer-risk"))
    elif sweep == "precision":
        for tag in ("0", "1"):
            arms.append(base[f"direct_d{tag}"])
            for precision in ("int4", "nvfp4", "int8"):
                arms.append(replace(base[f"hier_d{tag}"], name=f"hier_{precision}_d{tag}",
                                    replica_precision=precision))
    else:
        raise ValueError(f"Unknown sweep: {sweep}")
    return {arm.name: arm for arm in arms}


def batch_arms(
    batch_sizes: tuple[int, ...] = (1, 2, 4),
    deltas: tuple[float, ...] = (0.0,),
) -> dict[str, ArmConfig]:
    """Table 2 / BSZ figure sweep across B in {1,2,4,8} and exact/lossy deltas."""
    if not batch_sizes or any(b not in (1, 2, 4, 8) for b in batch_sizes):
        raise ValueError(f"Unsupported batch_sizes: {batch_sizes}")
    if not deltas or any(not (0.0 <= d < float("inf")) for d in deltas):
        raise ValueError(f"Unsupported deltas: {deltas}")

    max_tokens = 16384 if max(batch_sizes) >= 8 else 12288
    arms: list[ArmConfig] = []

    for delta in deltas:
        tag = delta_tag(delta)
        if delta == 0.0:
            for batch_size in batch_sizes:
                arms.extend([
                    ArmConfig(
                        name=f"bf16_b{batch_size}",
                        mode="bf16_ar",
                        head_precision=None,
                        replica_precision=None,
                        hier_mode="off",
                        max_total_tokens=max_tokens,
                        batch_size=batch_size,
                    ),
                    ArmConfig(
                        name=f"direct_w8_int8_d0_b{batch_size}",
                        mode="direct",
                        head_precision="int8",
                        replica_precision=None,
                        hier_mode="draft-w8",
                        delta=0.0,
                        max_total_tokens=max_tokens,
                        batch_size=batch_size,
                    ),
                    ArmConfig(
                        name=f"r3_hier_w8_int4_d0_b{batch_size}",
                        mode="head_to_replica",
                        head_precision="int4",
                        replica_precision="nvfp4",
                        hier_mode="hier",
                        delta=0.0,
                        buffer_cap=48,
                        early_risk=False,
                        shared_prefill=False,
                        fixed_rounds=3,
                        disable_overlap=True,
                        context_length=1280,
                        max_total_tokens=max_tokens,
                        batch_size=batch_size,
                    ),
                    ArmConfig(
                        name=f"replica_dflash_w8_int4_b{batch_size}",
                        mode="head_to_replica",
                        head_precision="int4",
                        replica_precision="nvfp4",
                        hier_mode="off",
                        max_total_tokens=max_tokens,
                        batch_size=batch_size,
                    ),
                ])
            arms.append(
                ArmConfig(
                    name="hier_full_d0_b1",
                    mode="head_to_replica",
                    head_precision="int4",
                    replica_precision="nvfp4",
                    hier_mode="hier",
                    delta=0.0,
                    buffer_cap=48,
                    early_risk=True,
                    shared_prefill=True,
                    disable_overlap=True,
                    context_length=1280,
                    max_total_tokens=max_tokens,
                    batch_size=1,
                )
            )
        else:
            use_early_risk = delta <= 0.0001
            full_cap = 48 if use_early_risk else 64
            for batch_size in batch_sizes:
                arms.extend([
                    ArmConfig(
                        name=f"direct_w8_int8_d{tag}_b{batch_size}",
                        mode="direct",
                        head_precision="int8",
                        replica_precision=None,
                        hier_mode="draft-w8",
                        delta=delta,
                        max_total_tokens=max_tokens,
                        batch_size=batch_size,
                    ),
                    ArmConfig(
                        name=f"r4_hier_w8_int4_d{tag}_b{batch_size}",
                        mode="head_to_replica",
                        head_precision="int4",
                        replica_precision="nvfp4",
                        hier_mode="hier",
                        delta=delta,
                        buffer_cap=64,
                        early_risk=False,
                        shared_prefill=False,
                        fixed_rounds=4,
                        disable_overlap=True,
                        context_length=1280,
                        max_total_tokens=max_tokens,
                        batch_size=batch_size,
                    ),
                ])
            arms.append(
                ArmConfig(
                    name=f"hier_full_d{tag}_b1",
                    mode="head_to_replica",
                    head_precision="int4",
                    replica_precision="nvfp4",
                    hier_mode="hier",
                    delta=delta,
                    buffer_cap=full_cap,
                    early_risk=use_early_risk,
                    shared_prefill=True,
                    disable_overlap=True,
                    context_length=1280,
                    max_total_tokens=max_tokens,
                    batch_size=1,
                )
            )
    return {arm.name: arm for arm in arms}


def select_guard_arms(arms: dict[str, ArmConfig]) -> list[ArmConfig]:
    """Select one max-concurrency guard arm per unique worker configuration."""
    by_sig: dict[tuple, ArmConfig] = {}
    for arm in arms.values():
        sig = (
            arm.mode,
            arm.head_precision,
            arm.replica_precision,
            arm.hier_mode,
            arm.delta,
            arm.fixed_rounds,
            arm.shared_prefill,
            arm.early_risk,
            arm.standalone_gamma,
            arm.standalone_draft_model,
        )
        prev = by_sig.get(sig)
        if prev is None or arm.batch_size > prev.batch_size:
            by_sig[sig] = arm
    return list(by_sig.values())


def build_arm_study(
    base_study: dict,
    arm: ArmConfig,
    *,
    smoke: bool = False,
    trace_path: str | None = None,
) -> tuple[dict, Trial]:
    """Derive a clean, isolated study dict and Trial for one arm."""
    study = copy.deepcopy(base_study)
    spec = study["models"][MODEL]
    sglang_opts = study.setdefault("sglang", {})
    if arm.max_total_tokens is not None:
        sglang_opts["max_total_tokens"] = int(arm.max_total_tokens)

    role = MODE_ENGINES[arm.mode][0]
    extra_args = {
        "target": ["--enable-metrics"],
        "replica": ["--fp4-gemm-backend", "marlin", "--enable-metrics"],
        "inner": ["--fp4-gemm-backend", "marlin", "--enable-metrics"],
        "target_drafted": ["--fp4-gemm-backend", "marlin", "--enable-metrics"],
    }
    if arm.disable_overlap:
        extra_args[role].append("--disable-overlap-schedule")
    if arm.context_length is not None:
        extra_args[role].extend(["--context-length", str(arm.context_length)])
    if arm.standalone_gamma is not None:
        if not arm.standalone_draft_model:
            raise ValueError(f"{arm.name}: standalone_gamma requires standalone_draft_model")
        extra_args["target"].extend([
            "--speculative-algorithm",
            "STANDALONE",
            "--speculative-draft-model-path",
            arm.standalone_draft_model,
            "--speculative-draft-model-quantization",
            "compressed-tensors",
            "--fp4-gemm-backend",
            "marlin",
            "--speculative-num-steps",
            str(arm.standalone_gamma),
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            str(arm.standalone_gamma + 1),
        ])
    sglang_opts["extra_args"] = extra_args

    extra_env: dict[str, str] = {"TINYML_HIER_MODE": arm.hier_mode}
    if arm.hier_mode == "draft-w8":
        extra_env["TINYML_HIER_DELTA"] = f"{arm.delta:g}"
    elif arm.hier_mode == "hier":
        extra_env.update({
            "TINYML_HIER_TARGET": spec["target"],
            "TINYML_HIER_BUFFER": str(arm.buffer_cap),
            "TINYML_HIER_DELTA": f"{arm.delta:g}",
            "TINYML_HIER_PIPELINE": "1",
            "TINYML_HIER_SHARED_PREFILL": "1" if arm.shared_prefill else "0",
            "TINYML_HIER_PREFILL_GRAPH": "0",
        })
        if spec.get("revision"):
            extra_env["TINYML_HIER_TARGET_REVISION"] = spec["revision"]
        if arm.shared_prefill:
            extra_env["TINYML_HIER_CHECK_PREFILL_KV"] = "1" if smoke else "0"
        if arm.early_risk:
            extra_env.update(HIER_EARLY_RISK_ENV)
        if arm.fixed_rounds is not None:
            extra_env["TINYML_BATCHED_HIER_ROUNDS"] = str(arm.fixed_rounds)
        if trace_path is not None:
            extra_env["TINYML_HIER_TRACE"] = str(trace_path)
    sglang_opts["extra_env"] = extra_env

    # Experiment.delta stays 0.0 because relaxed verification runs inside the plugin hook.
    experiment = Experiment(MODEL, arm.mode, arm.head_precision, arm.replica_precision, delta=0.0)
    trial = Trial(experiment, Schedule(arm.block_size, arm.buffer_cap), "smoke" if smoke else "evaluation")
    return study, trial


def build_server_argv_and_env(
    study: dict,
    trial: Trial,
    batch_size: int,
    *,
    check_checkpoints: bool = True,
) -> tuple[list[str], dict[str, str], str]:
    """Assemble SGLang server argv and env for one arm without starting the engine."""
    runtime = SGLangRuntime(trial.experiment, study, check_checkpoints=check_checkpoints)
    role = MODE_ENGINES[trial.experiment.mode][0]
    drafted = role in {"inner", "target_drafted"}
    spec = runtime._server_spec(role, trial.schedule.block_size if drafted else None)
    argv = launch.argv(spec)
    idx = argv.index("--max-running-requests") + 1
    argv[idx] = str(batch_size)
    if (
        check_checkpoints
        and "--speculative-algorithm" in argv
        and argv[argv.index("--speculative-algorithm") + 1] == "STANDALONE"
    ):
        draft_path = Path(argv[argv.index("--speculative-draft-model-path") + 1])
        if not draft_path.is_dir():
            raise NotImplementedError(f"Missing STANDALONE draft checkpoint: {draft_path}")
    env = launch.environment(spec)
    return argv, env, role


def clean_child_env(base_env: dict[str, str], server_env: dict[str, str]) -> dict[str, str]:
    """Return a clean subprocess env free of any leaked TINYML_HIER_* / BATCHED vars."""
    cleaned = {
        key: value
        for key, value in base_env.items()
        if not key.startswith(("TINYML_HIER_", "TINYML_BATCHED_HIER_"))
    }
    cleaned.update(server_env)
    return cleaned


def verify_arm_log(arm: ArmConfig, log_text: str, *, smoke: bool = False) -> None:
    """Assert expected plugin activation / non-activation proofs in the arm log."""
    has_hier = any(
        "tinyml_sglang:" in line and "HierDFlashWorker constructed over " in line and "(mode=hier)" in line
        for line in log_text.splitlines()
    )
    has_relaxed = any(
        "tinyml_sglang:" in line and " constructed over " in line and "(mode=relaxed)" in line
        for line in log_text.splitlines()
    )
    has_draft_w8_ready = "tinyml draft W8 ready" in log_text
    has_draft_w8_sampler = (
        "tinyml draft W8 graph sampler installed" in log_text
        or "tinyml draft W8 eager sampler used" in log_text
    )

    if arm.hier_mode == "off":
        if has_hier or has_relaxed or has_draft_w8_ready:
            raise ValueError(f"{arm.name}: plugin unexpectedly activated for mode=off")
    elif arm.hier_mode == "draft-w8":
        if not (has_draft_w8_ready and has_draft_w8_sampler):
            raise ValueError(f"{arm.name}: draft-w8 projection failed activation proof")
        if arm.delta > 0 and not has_relaxed:
            raise ValueError(f"{arm.name}: relaxed direct worker missing (mode=relaxed)")
        if arm.delta == 0 and (has_hier or has_relaxed):
            raise ValueError(f"{arm.name}: exact direct arm unexpectedly activated HierDFlashWorker")
    elif arm.hier_mode == "hier":
        if not has_hier:
            raise ValueError(f"{arm.name}: missing HierDFlashWorker (mode=hier) activation proof")
        if arm.shared_prefill:
            expected_copy = f"verified copies={smoke}"
            if "tinyml shared BF16 prefill active" not in log_text or expected_copy not in log_text:
                raise ValueError(
                    f"{arm.name}: missing shared prefill proof ({expected_copy})"
                )
        if arm.fixed_rounds is not None:
            expected_batch = (
                f"tinyml fixed-round BF16 verification active: "
                f"lanes={arm.batch_size} rounds={arm.fixed_rounds}"
            )
            if expected_batch not in log_text:
                raise ValueError(f"{arm.name}: missing batched hierarchy proof ({expected_batch})")
    else:
        raise ValueError(f"Unknown hier_mode: {arm.hier_mode}")


def select_smoke_prompts(
    manifest_rows: list[dict],
    kind: str,
    *,
    block_unit: int = 4,
) -> list[dict]:
    """Build deterministic short smoke sets with max_new_tokens=1, 2 edge cases."""
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in manifest_rows:
        by_dataset[row["dataset"]].append(row)

    if kind == "table1":
        if {"svamp", "bigcodebench", "chat", "translation"} <= set(by_dataset):
            svamp = by_dataset["svamp"]
            bcb = by_dataset["bigcodebench"]
            chat = by_dataset["chat"]
            trans = by_dataset["translation"]
            if len(svamp) < 2 or len(bcb) < 2 or len(chat) < 1 or len(trans) < 1:
                raise ValueError("Manifest lacks prompts for table1 6-prompt smoke")
            return [
                dict(svamp[0], max_new_tokens=96),
                dict(svamp[1], max_new_tokens=1),
                dict(bcb[0], max_new_tokens=96),
                dict(bcb[1], max_new_tokens=2),
                dict(chat[0], max_new_tokens=96),
                dict(trans[0], max_new_tokens=96),
            ]
        if {"gsm8k", "humaneval", "mbpp", "chat"} <= set(by_dataset):
            gsm = by_dataset["gsm8k"]
            he = by_dataset["humaneval"]
            mbpp = by_dataset["mbpp"]
            chat = by_dataset["chat"]
            if len(gsm) < 2 or len(he) < 2 or len(mbpp) < 1 or len(chat) < 1:
                raise ValueError("Manifest lacks prompts for standard table1 6-prompt smoke")
            return [
                dict(gsm[0], max_new_tokens=96),
                dict(gsm[1], max_new_tokens=1),
                dict(he[0], max_new_tokens=96),
                dict(he[1], max_new_tokens=2),
                dict(mbpp[0], max_new_tokens=96),
                dict(chat[0], max_new_tokens=96),
            ]
        if {"gsm8k", "humaneval"} <= set(by_dataset):
            gsm = by_dataset["gsm8k"]
            he = by_dataset["humaneval"]
            if len(gsm) < 3 or len(he) < 3:
                raise ValueError("Manifest lacks prompts for 2-dataset table1 6-prompt smoke")
            return [
                dict(gsm[0], max_new_tokens=96),
                dict(gsm[1], max_new_tokens=1),
                dict(gsm[2], max_new_tokens=64),
                dict(he[0], max_new_tokens=96),
                dict(he[1], max_new_tokens=2),
                dict(he[2], max_new_tokens=64),
            ]
        raise ValueError(f"Unsupported dataset mix for table1 smoke: {sorted(by_dataset)}")

    if kind == "batch":
        if block_unit not in (4, 8):
            raise ValueError(f"Unsupported smoke block_unit: {block_unit}")
        if {"svamp", "bigcodebench"} <= set(by_dataset):
            ds0, ds1 = by_dataset["svamp"], by_dataset["bigcodebench"]
        elif {"gsm8k", "humaneval"} <= set(by_dataset):
            ds0, ds1 = by_dataset["gsm8k"], by_dataset["humaneval"]
        else:
            raise ValueError(f"Unsupported dataset mix for batch smoke: {sorted(by_dataset)}")
        if len(ds0) < block_unit or len(ds1) < block_unit:
            raise ValueError(f"Manifest lacks prompts for batch {2 * block_unit}-prompt guard")
        # Two homogeneous blocks of size `block_unit`: block 0 exercises all lanes together,
        # block 1 exercises short-cap termination (1, 2) alongside longer lanes.
        caps0 = (80, 64, 48, 56) if block_unit == 4 else (80, 64, 48, 56, 72, 64, 48, 56)
        caps1 = (80, 64, 1, 2) if block_unit == 4 else (80, 64, 1, 2, 72, 48, 16, 32)
        return [
            *[dict(ds0[i], max_new_tokens=caps0[i], _block_index=0) for i in range(block_unit)],
            *[dict(ds1[i], max_new_tokens=caps1[i], _block_index=1) for i in range(block_unit)],
        ]
    raise ValueError(f"Unknown smoke kind: {kind}")


def resolve_batch_counts(manifest_rows: list[dict]) -> tuple[dict[str, int], tuple[str, ...]]:
    present = {row["dataset"] for row in manifest_rows}
    if set(STANDARD_BATCH_DATASETS) <= present:
        return dict(STANDARD_BATCH_COUNTS), STANDARD_BATCH_DATASETS
    if set(BATCH_DATASETS) <= present:
        return dict(BATCH_COUNTS), BATCH_DATASETS
    raise ValueError(f"Unsupported dataset mix for batch panel: {sorted(present)}")


def select_batch_panel(
    manifest_rows: list[dict],
    counts: dict[str, int] | None = None,
    *,
    block_unit: int = 4,
) -> list[dict]:
    """Select balanced homogeneous `block_unit`-prompt blocks interleaved round-robin across datasets."""
    if block_unit not in (4, 8):
        raise ValueError(f"Unsupported block_unit: {block_unit}")
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in manifest_rows:
        by_dataset[row["dataset"]].append(row)

    if counts is None:
        resolved_counts, dataset_order = resolve_batch_counts(manifest_rows)
    else:
        resolved_counts = dict(counts)
        dataset_order = tuple(resolved_counts.keys())

    blocks_by_dataset: dict[str, list[list[dict]]] = {}
    for dataset in dataset_order:
        needed = resolved_counts[dataset]
        if needed % block_unit != 0:
            raise ValueError(
                f"Batch panel count for {dataset} ({needed}) must be divisible by {block_unit}"
            )
        pool = by_dataset[dataset][:needed]
        if len(pool) < needed:
            raise ValueError(f"Need {needed} {dataset} rows, found {len(pool)}")
        blocks_by_dataset[dataset] = [
            pool[i : i + block_unit] for i in range(0, needed, block_unit)
        ]

    # Interleave homogeneous blocks round-robin across datasets.
    max_blocks = max(len(v) for v in blocks_by_dataset.values())
    ordered: list[dict] = []
    block_index = 0
    for idx in range(max_blocks):
        for dataset in dataset_order:
            if idx < len(blocks_by_dataset[dataset]):
                for row in blocks_by_dataset[dataset][idx]:
                    ordered.append(dict(row, _block_index=block_index))
                block_index += 1
    return ordered


def group_homogeneous_batches(panel_rows: list[dict], batch_size: int) -> list[list[dict]]:
    """Split homogeneous blocks into exact batches of size `batch_size` (1, 2, 4, or 8)."""
    if batch_size not in (1, 2, 4, 8):
        raise ValueError(f"Unsupported batch size: {batch_size}")
    if len(panel_rows) % batch_size != 0:
        raise ValueError("Panel size must be divisible by batch_size")

    groups: list[list[dict]] = []
    for start in range(0, len(panel_rows), batch_size):
        chunk = panel_rows[start : start + batch_size]
        datasets = {row["dataset"] for row in chunk}
        if len(datasets) != 1:
            raise ValueError(f"Batch at offset {start} is not homogeneous: {datasets}")
        groups.append(chunk)
    return groups


def summarize_speculative_records(
    rows: list[dict],
    groups: list[dict] | None = None,
) -> dict:
    """Compute throughput, latency, TTFT, accuracy, and direct/replica acceptance length tau."""
    by_ds: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_ds[row["dataset"]].append(row)

    groups_by_ds: dict[str, list[dict]] = defaultdict(list)
    if groups is not None:
        for grp in groups:
            groups_by_ds[grp["dataset"]].append(grp)

    def _agg(sub_rows: list[dict], sub_groups: list[dict] | None) -> dict:
        tokens = sum(r["completion_tokens"] for r in sub_rows)
        if sub_groups is not None:
            wall_s = sum(g["elapsed_s"] for g in sub_groups)
        else:
            wall_s = sum(r["latency_s"] for r in sub_rows)
        verify_ct = sum(int(r.get("spec_verify_ct") or 0) for r in sub_rows)
        proposed = sum(int(r.get("spec_num_proposed_drafts") or 0) for r in sub_rows)
        correct_drafts = sum(int(r.get("spec_num_correct_drafts") or 0) for r in sub_rows)
        decode_tokens = sum(max(0, r["completion_tokens"] - 1) for r in sub_rows)
        ttfts = [r["ttft_s"] for r in sub_rows if isinstance(r.get("ttft_s"), (int, float))]
        graded = [r["correct"] for r in sub_rows if type(r.get("correct")) is bool]
        out = {
            "prompts": len(sub_rows),
            "tokens": tokens,
            "wall_s": wall_s,
            "tok_per_s": (tokens / wall_s) if wall_s > 0 else 0.0,
            "mean_ttft_s": statistics.mean(ttfts) if ttfts else None,
            "median_ttft_s": statistics.median(ttfts) if ttfts else None,
            "spec_verify_ct": verify_ct,
            "spec_num_proposed_drafts": proposed,
            "spec_num_correct_drafts": correct_drafts,
            "tau": (1.0 + correct_drafts / verify_ct) if verify_ct > 0 else None,
            "tau_from_decode_tokens": (decode_tokens / verify_ct) if verify_ct > 0 else None,
            "cap_hits": sum(bool(r.get("cap_hit")) for r in sub_rows),
        }
        if len(graded) == len(sub_rows) and graded:
            out["correct"] = sum(graded)
            out["accuracy"] = sum(graded) / len(graded)
        return out

    result = {"all": _agg(rows, groups)}
    for ds in sorted(by_ds):
        result[ds] = _agg(by_ds[ds], groups_by_ds[ds] if groups is not None else None)
    return result


def summarize_hier_trace(
    records: list[dict],
    trace_rows: list[dict],
    *,
    width: int,
    batched: bool = False,
    expected_concurrency: int | None = None,
) -> dict:
    """Validate and aggregate hierarchical worker traces (single-request or batched)."""
    by_rid = {row["request_ids"][0]: row for row in records}
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in trace_rows:
        grouped[row["request"]].append(row)

    # Validate token-by-token replay against client-visible records.
    per_ds_cycles: dict[str, list[dict]] = defaultdict(list)
    peak_lanes = 0
    multi_lane_cycles = 0
    continued_rejections = 0

    for row in records:
        rid = row["request_ids"][0]
        cycles = grouped.get(rid, [])
        if row["completion_tokens"] > 1 and not cycles:
            raise ValueError(f"Missing hierarchy trace cycles for {row['prompt_id']} ({rid})")
        replay: list[int] = []
        origin = None
        for idx, cycle in enumerate(cycles):
            if batched:
                cands, best = cycle["candidates"], cycle["best"]
                if not cands or len(cands) != len(best) or len(cands) > min(width, cycle["remaining"]):
                    raise ValueError(f"Invalid batched trace slice for {rid}")
                exact_matches = [x == y for x, y in zip(cands, best, strict=True)]
                delta_val = float(cycle.get("delta") or 0.0)
                if delta_val > 0:
                    cycle_matches = cycle.get("matches")
                    if (
                        not isinstance(cycle_matches, list)
                        or len(cycle_matches) != len(cands)
                        or not all(type(m) is bool for m in cycle_matches)
                        or not all(m for m, ex in zip(cycle_matches, exact_matches, strict=True) if ex)
                    ):
                        raise ValueError(f"Invalid relaxed batched matches in trace for {rid}")
                    accepted = next((k for k, ok in enumerate(cycle_matches) if not ok), len(cands))
                else:
                    if "matches" in cycle and cycle["matches"] != exact_matches:
                        raise ValueError(f"Exact batched matches disagree with argmax for {rid}")
                    accepted = next((k for k, ok in enumerate(exact_matches) if not ok), len(cands))
                emitted = cands[:accepted] + best[accepted : accepted + 1]
                if cycle["accepted"] != accepted or cycle["emitted"] != emitted:
                    raise ValueError(f"Batched trace decision mismatch for {rid}")
                if origin is None:
                    origin = cycle["start"]
                if cycle["start"] != origin + len(replay):
                    raise ValueError(f"Batched KV length discontinuity for {rid}")
                peak_lanes = max(peak_lanes, cycle["batch_size"])
                if cycle["batch_size"] > 1:
                    multi_lane_cycles += 1
                if accepted < len(cands) and idx + 1 < len(cycles):
                    continued_rejections += 1
                replay.extend(emitted)
            else:
                validate_trace_decision(cycle)
                if cycle["start"] != row["prompt_tokens"] + len(replay):
                    raise ValueError(f"KV length discontinuity for {rid}")
                if len(cycle["emitted"]) != cycle["committed"] or cycle["drafted"] > width:
                    raise ValueError(f"Invalid trace count for {rid}")
                if cycle["accepted"] < cycle["drafted"] and idx + 1 < len(cycles):
                    continued_rejections += 1
                replay.extend(cycle["emitted"])
            per_ds_cycles[row["dataset"]].append(cycle)
        if replay != row["token_ids"][1:]:
            raise ValueError(
                f"Trace replay mismatch for {row['prompt_id']}: "
                f"{len(replay)} traced vs {len(row['token_ids']) - 1} emitted"
            )

    if batched and expected_concurrency is not None:
        if peak_lanes != expected_concurrency or (expected_concurrency > 1 and multi_lane_cycles == 0):
            raise ValueError(
                f"Expected peak lanes {expected_concurrency}, got peak={peak_lanes}, mixed={multi_lane_cycles}"
            )

    def _agg(cycles: list[dict]) -> dict:
        if not cycles:
            return {"checks": 0}
        if batched:
            lane_checks = len(cycles)
            verify_steps = sum(1.0 / c["batch_size"] for c in cycles)
            inner_rounds = sum(c["rounds"] for c in cycles)
            drafted = sum(len(c["candidates"]) for c in cycles)
            accepted = sum(c["accepted"] for c in cycles)
            committed = sum(len(c["emitted"]) for c in cycles)
            discarded = drafted - committed
            return {
                "checks": lane_checks,
                "verify_steps": verify_steps,
                "mean_active_lanes": lane_checks / verify_steps if verify_steps > 0 else 0.0,
                "peak_lanes": max(c["batch_size"] for c in cycles),
                "inner_rounds": inner_rounds,
                "drafted": drafted,
                "accepted": accepted,
                "committed": committed,
                "discarded": discarded,
                "tau_inner": drafted / inner_rounds if inner_rounds > 0 else 0.0,
                "tau_outer": committed / lane_checks,
                "accepted_per_check": accepted / lane_checks,
                "keep_rate_pct": 100.0 * accepted / drafted if drafted > 0 else 0.0,
                "discarded_per_cycle": discarded / lane_checks,
            }
        checks = len(cycles)
        inner_rounds = sum(len(c["round_tokens"]) for c in cycles)
        drafted = sum(c["drafted"] for c in cycles)
        accepted = sum(c["accepted"] for c in cycles)
        committed = sum(c["committed"] for c in cycles)
        discarded = drafted - committed
        return {
            "checks": checks,
            "inner_rounds": inner_rounds,
            "drafted": drafted,
            "accepted": accepted,
            "committed": committed,
            "discarded": discarded,
            "tau_inner": drafted / inner_rounds if inner_rounds > 0 else 0.0,
            "tau_outer": committed / checks,
            "accepted_per_check": accepted / checks,
            "keep_rate_pct": 100.0 * accepted / drafted if drafted > 0 else 0.0,
            "discarded_per_cycle": discarded / checks,
        }

    all_cycles = [c for seq in per_ds_cycles.values() for c in seq]
    result = {
        "all": _agg(all_cycles),
        "continued_rejections": continued_rejections,
    }
    if batched:
        result["peak_lanes"] = peak_lanes
        result["multi_lane_cycles"] = multi_lane_cycles
    for ds in sorted(per_ds_cycles):
        result[ds] = _agg(per_ds_cycles[ds])
    return result


def compare_trace_to_timed(timed_rows: list[dict], traced_rows: list[dict]) -> dict:
    timed = {r["prompt_id"]: r["token_ids"] for r in timed_rows}
    traced = {r["prompt_id"]: r["token_ids"] for r in traced_rows}
    if timed.keys() != traced.keys():
        raise ValueError("Timed and traced prompt sets differ")
    mismatched = sorted(pid for pid in timed if timed[pid] != traced[pid])
    return {
        "total": len(timed),
        "exact_match": len(timed) - len(mismatched),
        "mismatched_count": len(mismatched),
        "mismatched_prompt_ids": mismatched[:20],
    }


def _flush_cache_best_effort(engine) -> None:
    flush = getattr(engine, "flush_cache", None)
    if not callable(flush):
        return
    for attempt in range(3):
        result = flush()
        if result is not False:
            return
        sleep(0.05 * (attempt + 1))


def run_worker(payload_path: Path) -> None:
    """Execute one arm inside an isolated child process."""
    import sglang
    from sglang.srt.server_args import prepare_server_args

    payload = json.loads(payload_path.read_text())
    arm = ArmConfig(**payload["arm"])
    base_study = payload["study"]
    prompts = payload["prompts"]
    dest = Path(payload["dest"])
    smoke = bool(payload["smoke"])
    trace_path = payload.get("trace_path")
    manifest_sha = payload["manifest_sha256"]

    study, trial = build_arm_study(base_study, arm, smoke=smoke, trace_path=trace_path)
    argv, server_env, role = build_server_argv_and_env(study, trial, arm.batch_size)
    os.environ.update(server_env)

    rt = SGLangRuntime(trial.experiment, study)
    eos = rt.eos_token_ids
    thinking = bool(study["thinking"])

    groups_prompts = (
        [[p] for p in prompts]
        if arm.batch_size == 1
        else group_homogeneous_batches(prompts, arm.batch_size)
    )

    encoded_groups = []
    for grp_idx, group in enumerate(groups_prompts):
        items = []
        for pos, prompt in enumerate(group):
            prefix = rt.encode(format_prompt(prompt), thinking)
            requested = prompt.get("max_new_tokens") if smoke else None
            cap = generation_budget(study, len(prefix), requested)
            items.append((prompt, prefix, cap, fill_request(prefix, cap, eos), pos))
        encoded_groups.append((grp_idx, items))

    effective = prepare_server_args(argv)
    if effective.max_running_requests != arm.batch_size:
        raise ValueError(
            f"Expected max_running_requests={arm.batch_size}, got {effective.max_running_requests}"
        )

    started = perf_counter()
    engine = sglang.Engine(server_args=effective)
    info = json.loads(json.dumps(engine.get_server_info(), default=str))
    resolved = {k: info[k] for k in RESOLVED_KEYS if k in info}
    study_sha = hashlib.sha256(json.dumps(study, sort_keys=True).encode()).hexdigest()

    records: list[dict] = []
    groups_out: list[dict] = []
    try:
        # Disjoint warm-up activating all B lanes, followed by radix-cache flush.
        if arm.batch_size == 1:
            warm_texts = [WARMUP_PROMPT]
        else:
            warm_texts = [
                f"{WARMUP_PROMPT} Focus on detail {n + 1}." for n in range(arm.batch_size)
            ]
        warm_ids = [list(rt.encode(text, thinking)) for text in warm_texts]
        warm_params = [
            fill_request(tuple(ids), WARMUP_MAX_NEW_TOKENS, eos)["sampling_params"]
            for ids in warm_ids
        ]
        engine.generate(input_ids=warm_ids, sampling_params=warm_params)
        _flush_cache_best_effort(engine)

        for grp_idx, items in encoded_groups:
            rids = [uuid4().hex for _ in items]
            t0 = perf_counter()
            results = engine.generate(
                input_ids=[req["input_ids"] for _, _, _, req, _ in items],
                sampling_params=[req["sampling_params"] for _, _, _, req, _ in items],
                rid=rids,
            )
            elapsed = perf_counter() - t0
            if isinstance(results, dict):
                results = [results]
            if [r["meta_info"]["id"] for r in results] != rids:
                raise ValueError("Batch response IDs differ from submitted order")

            group_dataset = items[0][0]["dataset"]
            block_indices = sorted({item[0].get("_block_index") for item in items if "_block_index" in item[0]})
            groups_out.append({
                "group_index": grp_idx,
                "dataset": group_dataset,
                "size": len(items),
                "block_indices": block_indices,
                "elapsed_s": elapsed,
                "prompt_ids": [p["prompt_id"] for p, _, _, _, _ in items],
            })

            for (prompt, prefix, cap, _, pos), raw_res in zip(items, results, strict=True):
                filled = parse_fill(raw_res, eos)
                tokens = list(filled.tokens)
                if (
                    not 0 < len(tokens) <= cap
                    or any(tok in eos for tok in tokens[:-1])
                    or (len(tokens) < cap and tokens[-1] not in eos)
                ):
                    raise ValueError(
                        f"{arm.name}/{prompt['prompt_id']}: invalid stopping "
                        f"(len={len(tokens)}, cap={cap}, last={tokens[-1] if tokens else None})"
                    )
                text = rt.decode(tuple(tokens))
                cap_hit = len(tokens) == cap and tokens[-1] not in eos
                ttft = filled.first_token_s if filled.first_token_s is not None else elapsed
                ttft_source = (
                    "server_first_token_latency"
                    if filled.first_token_s is not None
                    else "client_response"
                )
                counters = {
                    "spec_verify_ct": filled.rounds,
                    "spec_num_proposed_drafts": filled.proposed,
                    "spec_num_correct_drafts": filled.accepted,
                }
                if arm.hier_mode == "hier":
                    counters["hierarchy_outer_checks"] = filled.rounds
                elif arm.mode == "direct" or arm.standalone_gamma is not None:
                    counters["bf16_verification_calls"] = filled.rounds or len(tokens)
                    counters["bf16_verification_proposed"] = filled.proposed
                    counters["bf16_verification_accepted"] = filled.accepted
                elif arm.mode == "head_to_replica":
                    counters["replica_verification_calls"] = filled.rounds or len(tokens)
                    counters["replica_verification_proposed"] = filled.proposed
                    counters["replica_verification_accepted"] = filled.accepted

                records.append({
                    "schema_version": 1,
                    "manifest_sha256": manifest_sha,
                    "study_sha256": study_sha,
                    "phase": trial.phase,
                    "experiment_id": trial.experiment.id,
                    "trial": trial.to_dict(),
                    "arm": arm.name,
                    "batch_size": arm.batch_size,
                    "group_index": grp_idx,
                    "block_index": prompt.get("_block_index"),
                    "position_in_batch": pos,
                    "prompt_id": prompt["prompt_id"],
                    "dataset": prompt["dataset"],
                    "split": prompt["split"],
                    "repetition": 0,
                    "expected_repetitions": 1,
                    "backend": {
                        "backend": "sglang",
                        "synthetic": False,
                        "arm": arm.name,
                        "role": role,
                        "batch_size": arm.batch_size,
                        "configured_plugin": {
                            k: v for k, v in server_env.items() if k.startswith("TINYML_")
                        },
                        "resolved": resolved,
                    },
                    "prompt_tokens": len(prefix),
                    "generation_budget": cap,
                    "max_seq_len": study.get("max_seq_len"),
                    "correct": grade(prompt, text),
                    "exact_match": None,
                    "completion": text,
                    "token_ids": tokens,
                    "completion_tokens": len(tokens),
                    "cap_hit": cap_hit,
                    "latency_s": elapsed,
                    "batch_latency_s": elapsed,
                    "server_e2e_s": filled.server_seconds,
                    "ttft_s": ttft,
                    "ttft_source": ttft_source,
                    "tokens_per_second": len(tokens) / elapsed if elapsed > 0 else 0.0,
                    "request_id": filled.request_id,
                    "request_ids": [filled.request_id],
                    "cached_tokens": filled.cached_tokens,
                    "spec_verify_ct": filled.rounds,
                    "spec_num_proposed_drafts": filled.proposed,
                    "spec_num_correct_drafts": filled.accepted,
                    "counters": counters,
                    "status": "ok",
                })
    finally:
        engine.shutdown()
        rt.close()

    total_wall = perf_counter() - started
    is_speculative = arm.mode != "bf16_ar" or arm.standalone_gamma is not None
    if is_speculative and not any(r["spec_verify_ct"] > 0 for r in records):
        raise ValueError(f"{arm.name}: SGLang returned zero speculative verification counts")

    dest.mkdir(parents=True, exist_ok=True)
    _write_jsonl_overwrite(dest / "records.jsonl", records)
    _write_json_overwrite(dest / "groups.json", groups_out)
    _write_json_overwrite(
        dest / "meta.json",
        {
            "arm": asdict(arm),
            "role": role,
            "argv": argv,
            "env": server_env,
            "resolved": resolved,
            "total_wall_s": total_wall,
            "prompts": len(records),
            "tokens": sum(r["completion_tokens"] for r in records),
        },
    )


def _invoke_logged(
    arguments: list[str],
    log_path: Path,
    env: dict[str, str],
) -> str:
    """Spawn a child Python process, teeing stdout+stderr live and into `log_path`."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as sink:
        proc = subprocess.Popen(
            [sys.executable, "-u", *arguments],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
        )

        def _copy():
            for chunk in proc.stdout:
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                sink.write(chunk)
                sink.flush()

        reader = threading.Thread(target=_copy, daemon=True)
        reader.start()
        code = proc.wait()
        reader.join(timeout=15)
    text = log_path.read_text(errors="replace")
    if code != 0:
        raise subprocess.CalledProcessError(code, proc.args)
    return text


def _run_arm_subprocess(
    arm: ArmConfig,
    base_study: dict,
    prompts: list[dict],
    dest: Path,
    *,
    manifest_sha: str,
    smoke: bool = False,
    trace_path: Path | None = None,
) -> tuple[list[dict], list[dict]]:
    if (
        not smoke
        and (dest / "meta.json").exists()
        and (dest / "records.jsonl").exists()
        and (dest / "groups.json").exists()
        and (dest / "run.log").exists()
        and (trace_path is None or trace_path.exists())
    ):
        rows = read_jsonl(dest / "records.jsonl")
        groups = json.loads((dest / "groups.json").read_text())
        if len(rows) == len(prompts) and rows and rows[0].get("manifest_sha256") == manifest_sha:
            verify_arm_log(arm, (dest / "run.log").read_text(errors="replace"), smoke=False)
            print(f"\n=== [REUSED] {arm.name} (B={arm.batch_size}, n={len(rows)}) ===", flush=True)
            return rows, groups

    dest.mkdir(parents=True, exist_ok=True)
    if trace_path is not None and trace_path.exists():
        trace_path.unlink()
    payload_path = dest / "worker_payload.json"
    _write_json_overwrite(
        payload_path,
        {
            "arm": asdict(arm),
            "study": base_study,
            "prompts": prompts,
            "dest": str(dest),
            "manifest_sha256": manifest_sha,
            "smoke": smoke,
            "trace_path": str(trace_path) if trace_path is not None else None,
        },
    )
    study, trial = build_arm_study(
        base_study,
        arm,
        smoke=smoke,
        trace_path=str(trace_path) if trace_path is not None else None,
    )
    _, server_env, _ = build_server_argv_and_env(study, trial, arm.batch_size)
    child_env = clean_child_env(dict(os.environ), server_env)
    print(f"\n=== [{('SMOKE' if smoke else 'TRACE' if trace_path else 'TIMED')}] {arm.name} (B={arm.batch_size}, n={len(prompts)}) ===", flush=True)
    log_text = _invoke_logged(
        ["-m", "sglang_engine.exp2_runner", "_worker", str(payload_path)],
        dest / "run.log",
        child_env,
    )
    verify_arm_log(arm, log_text, smoke=smoke)
    rows = read_jsonl(dest / "records.jsonl")
    groups = json.loads((dest / "groups.json").read_text())
    if len(rows) != len(prompts):
        raise ValueError(f"{arm.name}: expected {len(prompts)} records, got {len(rows)}")
    return rows, groups


def _run_divergence(
    study_path: Path,
    manifest_path: Path,
    arm_records: dict[str, list[dict]],
    output_dir: Path,
) -> dict:
    """Run sglang_engine.divergence once over all non-bf16 arms vs bf16."""
    combined_path = output_dir / "divergence_input.jsonl"
    combined_rows: list[dict] = []
    for row in arm_records["bf16"]:
        combined_rows.append(row)
    candidate_count = 0
    for arm_name, rows in arm_records.items():
        if arm_name == "bf16":
            continue
        candidate_count += 1
        for row in rows:
            tagged = dict(row)
            tagged["experiment_id"] = arm_name
            tagged["trial"] = copy.deepcopy(row["trial"])
            tagged["trial"]["experiment"]["mode"] = arm_name
            combined_rows.append(tagged)
    _write_jsonl_overwrite(combined_path, combined_rows)

    div_out = output_dir / "divergence.json"
    if div_out.exists():
        div_out.unlink()
    child_env = clean_child_env(dict(os.environ), {"TINYML_HIER_MODE": "off"})
    print(f"\n=== [DIVERGENCE] Scoring {candidate_count} candidate arms against bf16 ===", flush=True)
    _invoke_logged(
        [
            "-m",
            "sglang_engine.divergence",
            "--study",
            str(study_path),
            "--model",
            MODEL,
            "--records",
            str(combined_path),
            "--manifest",
            str(manifest_path),
            "--output",
            str(div_out),
        ],
        output_dir / "divergence.log",
        child_env,
    )
    return json.loads(div_out.read_text())


def run_table1(
    study_path: Path,
    manifest_path: Path,
    output_dir: Path,
    *,
    smoke_only: bool = False,
    selected_arms: list[str] | None = None,
    sweep: str | None = None,
) -> dict:
    from tools.engaging_stats import comparison

    base_study = load_study(study_path)
    manifest_rows = read_jsonl(manifest_path)
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    all_arms = sweep_arms(sweep) if sweep else table1_arms()
    if sweep == "precision":
        # Keep the vocabulary projection BF16 for all three body precisions.
        for precision in ("int4", "nvfp4", "int8"):
            base_study["sglang"]["checkpoints"][f"{MODEL}/replica/{precision}"] = (
                QUANTSPEC_DRAFT_MODEL.replace("nvfp4-a16", precision)
                if precision != "nvfp4" else QUANTSPEC_DRAFT_MODEL
            )
    arm_order = selected_arms or list(all_arms)
    for name in arm_order:
        if name not in all_arms:
            raise ValueError(f"Unknown table1 arm: {name}")

    output_dir.mkdir(parents=True, exist_ok=True)
    smoke_prompts = select_smoke_prompts(manifest_rows, "table1")

    smoke_summary = {}
    for arm_name in arm_order:
        arm = all_arms[arm_name]
        smoke_dest = output_dir / "smoke" / arm_name
        trace_file = smoke_dest / "trace.jsonl" if arm.hier_mode == "hier" else None
        rows, _ = _run_arm_subprocess(
            arm,
            base_study,
            smoke_prompts,
            smoke_dest,
            manifest_sha=manifest_sha,
            smoke=True,
            trace_path=trace_file,
        )
        entry = {"records": len(rows), "tokens": sum(r["completion_tokens"] for r in rows)}
        if trace_file is not None:
            tr = summarize_hier_trace(
                rows, read_jsonl(trace_file), width=arm.buffer_cap, batched=False
            )
            if tr["all"]["checks"] < 1:
                raise ValueError(f"Smoke trace for {arm_name} recorded zero BF16 checks")
            entry["trace"] = tr
        smoke_summary[arm_name] = entry

    _write_json_overwrite(output_dir / "smoke_summary.json", smoke_summary)
    if smoke_only:
        print("Table 1 smoke gate PASSED.", flush=True)
        return {"smoke": smoke_summary}

    # Uninstrumented timed passes across all manifest prompts.
    timed_records: dict[str, list[dict]] = {}
    metrics: dict[str, dict] = {}
    for arm_name in arm_order:
        arm = all_arms[arm_name]
        rows, groups = _run_arm_subprocess(
            arm,
            base_study,
            manifest_rows,
            output_dir / arm_name,
            manifest_sha=manifest_sha,
            smoke=False,
        )
        timed_records[arm_name] = rows
        metrics[arm_name] = summarize_speculative_records(rows, groups)

    # Keep companion traces separate from the timed run, including for sweep arms.
    trace_summaries: dict[str, dict] = {}
    trace_replay_checks: dict[str, dict] = {}
    for arm_name in arm_order:
        arm = all_arms[arm_name]
        if arm.hier_mode != "hier":
            continue
        trace_dest = output_dir / "traces" / arm_name
        trace_file = trace_dest / "trace.jsonl"
        traced_rows, _ = _run_arm_subprocess(
            arm,
            base_study,
            manifest_rows,
            trace_dest,
            manifest_sha=manifest_sha,
            smoke=False,
            trace_path=trace_file,
        )
        trace_summaries[arm_name] = summarize_hier_trace(
            traced_rows, read_jsonl(trace_file), width=arm.buffer_cap, batched=False
        )
        trace_replay_checks[arm_name] = compare_trace_to_timed(
            timed_records[arm_name], traced_rows
        )

    # Paired bootstrap comparisons.
    paired: dict[str, dict] = {}
    if "bf16" in timed_records:
        for arm_name in arm_order:
            if arm_name != "bf16":
                paired[f"{arm_name}_vs_bf16"] = comparison(
                    timed_records["bf16"], timed_records[arm_name]
                )
    matched = [
        (name, f"direct_d{delta_tag(all_arms[name].delta)}")
        for name in arm_order if all_arms[name].hier_mode == "hier"
    ]
    for cand_name, ref_name in (
        *matched,
        ("hier_d0", "direct_stock_d0"),
        ("hier_d0", "quantspec_g8"),
        ("direct_d0", "direct_stock_d0"),
        ("hier_ties", "direct_ties"),
    ):
        if cand_name in timed_records and ref_name in timed_records:
            paired[f"{cand_name}_vs_{ref_name}"] = comparison(
                timed_records[ref_name], timed_records[cand_name]
            )

    divergence_result = None
    if "bf16" in timed_records and len(timed_records) > 1:
        divergence_result = _run_divergence(
            study_path, manifest_path, timed_records, output_dir
        )

    summary = {
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "prompts": len(manifest_rows),
        "arms": arm_order,
        "sweep": sweep,
        "smoke": smoke_summary,
        "metrics": metrics,
        "traces": trace_summaries,
        "trace_vs_timed": trace_replay_checks,
        "paired": paired,
        "divergence_summary": divergence_result["summary"] if divergence_result else None,
    }
    _write_json_overwrite(output_dir / "summary.json", summary)
    print(f"Table 1 complete -> {output_dir / 'summary.json'}", flush=True)
    return summary


def run_batch(
    study_path: Path,
    manifest_path: Path,
    output_dir: Path,
    *,
    smoke_only: bool = False,
    batch_sizes: tuple[int, ...] = (1, 2, 4),
    deltas: tuple[float, ...] = (0.0,),
    selected_arms: list[str] | None = None,
) -> dict:
    base_study = load_study(study_path)
    manifest_rows = read_jsonl(manifest_path)
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    full_arms = batch_arms(batch_sizes, deltas)
    if selected_arms is not None:
        for name in selected_arms:
            if name not in full_arms:
                raise ValueError(f"Unknown batch arm: {name}")
        all_arms = {name: full_arms[name] for name in selected_arms}
    else:
        all_arms = full_arms

    block_unit = 8 if max(batch_sizes) >= 8 else 4
    output_dir.mkdir(parents=True, exist_ok=True)
    guard_prompts = select_smoke_prompts(manifest_rows, "batch", block_unit=block_unit)
    guard_arms = select_guard_arms(all_arms)

    # Upfront multi-lane guard verifying graph capture, plugin proofs, and traced lane replay
    # at max(batch_sizes) per unique worker configuration.
    guard_summary = {}
    for arm in guard_arms:
        arm_name = arm.name
        guard_dest = output_dir / "guard" / arm_name
        trace_file = guard_dest / "cycles.jsonl" if arm.hier_mode == "hier" else None
        rows, _ = _run_arm_subprocess(
            arm,
            base_study,
            guard_prompts,
            guard_dest,
            manifest_sha=manifest_sha,
            smoke=True,
            trace_path=trace_file,
        )
        entry = {"records": len(rows), "tokens": sum(r["completion_tokens"] for r in rows)}
        if trace_file is not None:
            tr = summarize_hier_trace(
                rows,
                read_jsonl(trace_file),
                width=arm.buffer_cap,
                batched=(arm.fixed_rounds is not None),
                expected_concurrency=arm.batch_size if arm.fixed_rounds is not None else None,
            )
            if tr["all"]["checks"] < 1:
                raise ValueError(f"Batch guard for {arm_name} recorded zero BF16 checks")
            entry["trace"] = tr
        guard_summary[arm_name] = entry

    _write_json_overwrite(output_dir / "guard_summary.json", guard_summary)
    if smoke_only:
        print("Table 2 batch guard PASSED.", flush=True)
        return {"guard": guard_summary}

    resolved_counts, _ = resolve_batch_counts(manifest_rows)
    panel_rows = select_batch_panel(manifest_rows, resolved_counts, block_unit=block_unit)
    _write_jsonl_overwrite(output_dir / f"panel_{len(panel_rows)}.jsonl", panel_rows)

    timed_records: dict[str, list[dict]] = {}
    timed_groups: dict[str, list[dict]] = {}
    metrics: dict[str, dict] = {}
    for arm_name, arm in all_arms.items():
        rows, groups = _run_arm_subprocess(
            arm,
            base_study,
            panel_rows,
            output_dir / arm_name,
            manifest_sha=manifest_sha,
            smoke=False,
        )
        timed_records[arm_name] = rows
        timed_groups[arm_name] = groups
        metrics[arm_name] = summarize_speculative_records(rows, groups)

    # Companion traced passes on all hierarchical arms (r3_hier, r4_hier, hier_full anchors).
    trace_summaries: dict[str, dict] = {}
    trace_replay_checks: dict[str, dict] = {}
    trace_arm_names = [name for name, arm in all_arms.items() if arm.hier_mode == "hier"]
    for arm_name in trace_arm_names:
        arm = all_arms[arm_name]
        trace_dest = output_dir / "traces" / arm_name
        trace_file = trace_dest / "cycles.jsonl"
        traced_rows, _ = _run_arm_subprocess(
            arm,
            base_study,
            panel_rows,
            trace_dest,
            manifest_sha=manifest_sha,
            smoke=False,
            trace_path=trace_file,
        )
        trace_summaries[arm_name] = summarize_hier_trace(
            traced_rows,
            read_jsonl(trace_file),
            width=arm.buffer_cap,
            batched=(arm.fixed_rounds is not None),
            expected_concurrency=arm.batch_size if arm.fixed_rounds is not None else None,
        )
        trace_replay_checks[arm_name] = compare_trace_to_timed(
            timed_records[arm_name], traced_rows
        )

    summary = {
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "panel_prompts": len(panel_rows),
        "block_unit": block_unit,
        "batch_counts": dict(resolved_counts),
        "batch_sizes": list(batch_sizes),
        "deltas": list(deltas),
        "arms": list(all_arms),
        "guard_arms": [a.name for a in guard_arms],
        "guard": guard_summary,
        "metrics": metrics,
        "traces": trace_summaries,
        "trace_vs_timed": trace_replay_checks,
    }
    _write_json_overwrite(output_dir / "summary.json", summary)
    print(f"Table 2 batch sweep complete -> {output_dir / 'summary.json'}", flush=True)
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    t1 = sub.add_parser("table1", help="Run Table 1 (B=1, 12 arms) on manifest")
    t1.add_argument("--study", type=Path, default=Path("experiments/studies/study.exp2.l40s.toml"))
    t1.add_argument("--manifest", type=Path, default=Path("data/manifests/untouched_v1.jsonl"))
    t1.add_argument("--output", type=Path, required=True)
    t1.add_argument("--smoke-only", action="store_true")
    t1.add_argument("--arms", help="Optional comma-separated subset of arms")
    t1.add_argument("--sweep", choices=SWEEPS, help="Use a matched sweep instead of the 12 defaults")

    tb = sub.add_parser("batch", help="Run Table 2 / BSZ sweep (B=1,2,4,8 across deltas)")
    tb.add_argument("--study", type=Path, default=Path("experiments/studies/study.exp2.l40s.toml"))
    tb.add_argument("--manifest", type=Path, default=Path("data/manifests/untouched_v1.jsonl"))
    tb.add_argument("--output", type=Path, required=True)
    tb.add_argument("--smoke-only", action="store_true")
    tb.add_argument("--batches", default="1,2,4")
    tb.add_argument("--deltas", default="0.0")
    tb.add_argument("--arms", help="Optional comma-separated subset of batch arms")

    sg = sub.add_parser("smoke_gate", help="Combined Phase 2 smoke gate for new Table 1 + B=8 arms")
    sg.add_argument("--study", type=Path, default=Path("experiments/studies/study.exp2.l40s.toml"))
    sg.add_argument("--manifest", type=Path, default=Path("data/manifests/standard_v1.jsonl"))
    sg.add_argument("--output", type=Path, required=True)
    sg.add_argument(
        "--table1-arms",
        default="direct_stock_d0,quantspec_g8,direct_d1,hier_d1",
    )
    sg.add_argument(
        "--batch-arms",
        default="r3_hier_w8_int4_d0_b8,direct_w8_int8_d1_b8,r4_hier_w8_int4_d1_b8",
    )

    wk = sub.add_parser("_worker", help="Internal isolated arm worker")
    wk.add_argument("payload", type=Path)

    args = parser.parse_args(argv)
    if args.command == "_worker":
        run_worker(args.payload)
    elif args.command == "table1":
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else None
        run_table1(
            args.study,
            args.manifest,
            args.output,
            smoke_only=args.smoke_only,
            selected_arms=arms,
            sweep=args.sweep,
        )
    elif args.command == "batch":
        batches = tuple(int(x.strip()) for x in args.batches.split(",") if x.strip())
        deltas = tuple(float(x.strip()) for x in args.deltas.split(",") if x.strip())
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else None
        run_batch(
            args.study,
            args.manifest,
            args.output,
            smoke_only=args.smoke_only,
            batch_sizes=batches,
            deltas=deltas,
            selected_arms=arms,
        )
    elif args.command == "smoke_gate":
        t1_arms = [x.strip() for x in args.table1_arms.split(",") if x.strip()]
        b_arms = [x.strip() for x in args.batch_arms.split(",") if x.strip()]
        args.output.mkdir(parents=True, exist_ok=True)
        t1_res = run_table1(
            args.study,
            args.manifest,
            args.output / "table1",
            smoke_only=True,
            selected_arms=t1_arms,
        )
        b_res = run_batch(
            args.study,
            args.manifest,
            args.output / "batch8",
            smoke_only=True,
            batch_sizes=(8,),
            deltas=(0.0, 1.0),
            selected_arms=b_arms,
        )
        _write_json_overwrite(args.output / "summary.json", {"table1": t1_res, "batch8": b_res})
        print(f"Combined Phase 2 smoke gate PASSED -> {args.output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
