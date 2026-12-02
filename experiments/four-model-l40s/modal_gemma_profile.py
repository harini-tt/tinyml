"""Compare Gemma's native DFlash phases on matched math and chat prompts."""

import hashlib
import json
import random
import subprocess
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import modal

from modal_b200 import REMOTE, STORAGE, install_sglang_plugin, serve_image, volume


MANIFEST_SHA = "e68e4977b32fbbe382eb0dca34c999e6138664a22a7f5b94fcb3b90b6d3b27ed"
RUN = STORAGE / "runs/gemma-l40s-phase-profile-v1"
ARMS = ("direct_stock_d0", "hier_d0")
DOMAIN_COUNTS = {"gsm8k": 16, "chat": 16}
app = modal.App("tinyml-gemma-l40s-profile")
if modal.is_local():
    serve_image = serve_image.add_local_python_source("modal_b200")


def select_panel(rows):
    rng = random.Random(42)
    return [
        row for dataset, count in DOMAIN_COUNTS.items()
        for row in rng.sample(
            sorted((r for r in rows if r["dataset"] == dataset), key=lambda r: r["prompt_id"]),
            count,
        )
    ]


def summarize_phases(rows, events, hierarchical):
    by_request = defaultdict(list)
    for event in events:
        by_request[event["request_id"]].append(event)
    required = {"draft_forward", "bf16_verify"}
    if hierarchical:
        required.add("middle_verify")
    result = {}
    for dataset in DOMAIN_COUNTS:
        tokens = 0
        seconds = Counter()
        calls = Counter()
        subset = [r for r in rows if r["dataset"] == dataset]
        if len(subset) != DOMAIN_COUNTS[dataset]:
            raise ValueError(f"Incomplete profiled dataset {dataset}")
        for row in subset:
            tokens += row["completion_tokens"]
            steps = by_request[row["request_id"]]
            seen = set()
            for step in steps:
                stage = step["stage"]
                seconds[stage] += step["elapsed_s"]
                for phase, (duration, count) in step["phases"].items():
                    seconds[phase] += duration
                    calls[phase] += count
                    seen.add(phase)
            if seen != required or not any(step["stage"] == "prefill" for step in steps):
                raise ValueError(f"Missing or unexpected profile phases for {row['prompt_id']}: {seen}")
        seconds["other_decode"] = seconds["decode"] - sum(seconds[p] for p in required)
        if seconds["other_decode"] < 0 or tokens <= 0:
            raise ValueError("Profile phase totals do not fit inside decode time")
        result[dataset] = {
            "prompts": len(subset), "tokens": tokens,
            "seconds": dict(seconds), "calls": dict(calls),
            "ms_per_output_token": {p: 1000 * value / tokens for p, value in seconds.items()},
        }
    return result


@app.function(
    image=serve_image, gpu="L40S", cpu=8, memory=65536,
    volumes={str(STORAGE): volume}, timeout=90 * 60, max_containers=1,
)
def run_profile():
    from config import load_study
    from data import read_jsonl
    from sglang_engine.exp2_runner import _run_arm_subprocess, compare_trace_to_timed, table1_arms
    from sglang_engine.gemma_replica import SERVING, stage_replica
    from tools.engaging_stats import comparison

    volume.reload()
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], text=True,
    ).strip()
    if "\n" in gpu or not gpu.startswith("NVIDIA L40S, "):
        raise ValueError(f"Expected one L40S, got {gpu}")
    manifest = STORAGE / "data/manifests/standard_v1.jsonl"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unexpected Standard manifest digest")
    panel = select_panel(read_jsonl(manifest))
    panel_sha = hashlib.sha256(json.dumps(panel, sort_keys=True).encode()).hexdigest()
    install_sglang_plugin()

    study = load_study(REMOTE / "study.gemma-profile-l40s.toml")
    stage_replica(SERVING, Path(study["sglang"]["checkpoints"]["gemma4_12b/replica/nvfp4"]))
    study["sglang"]["checkpoints"]["gemma4_12b/replica/nvfp4"] = str(SERVING)
    study["transfer_block_size"] = 16
    output = RUN / f"attempt-{uuid4().hex[:12]}"
    print(f"Gemma profile artifacts: {output}", flush=True)
    output.mkdir(parents=True)
    try:
        arms = table1_arms()
        clean_outputs = {}
        profiles = {}
        for mode in ("timing", "profile"):
            for key in ARMS:
                arm = replace(arms[key], block_size=16)
                dest = output / mode / key
                phase_path = dest / "phases.jsonl"
                arm_study = dict(study)
                if mode == "profile":
                    arm_study["gemma_phase_path"] = str(phase_path)
                rows, _ = _run_arm_subprocess(arm, arm_study, panel, dest, manifest_sha=panel_sha)
                if mode == "timing":
                    clean_outputs[key] = rows
                else:
                    replay = compare_trace_to_timed(clean_outputs[key], rows)
                    profiles[key] = {
                        "profile_vs_timed": replay,
                        "by_dataset": summarize_phases(rows, read_jsonl(phase_path), key == "hier_d0"),
                    }
                print(f"Gemma {mode} complete for {key}", flush=True)
        report = {
            "gpu": gpu, "manifest_sha256": MANIFEST_SHA, "panel_sha256": panel_sha,
            "prompt_ids": [row["prompt_id"] for row in panel],
            "timing": comparison(clean_outputs[ARMS[0]], clean_outputs[ARMS[1]]),
            "profiles": profiles,
        }
        with (output / "profile-summary.json").open("x") as stream:
            json.dump(report, stream, indent=2)
        print(f"Gemma profile report saved at {output / 'profile-summary.json'}", flush=True)
    finally:
        volume.commit()
