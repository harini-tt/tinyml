"""Test the effect of using the team’s 276 calibration prompts on three targets."""

import hashlib
import json
import os
import subprocess
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import modal

from modal_b200 import REMOTE, STORAGE, install_sglang_plugin, quant_image, serve_image, volume


APP_NAME = "tinyml-l40s-matched-calibration"
ROOT = STORAGE / "runs/matched-calibration-l40s-v1"
CHECKPOINTS = STORAGE / "checkpoints/sglang"
CALIBRATION = STORAGE / "data/manifests/quantcal-q276-rebuilt.jsonl"
EVALUATION = STORAGE / "data/manifests/standard_v1.jsonl"
CAL_SHA = "289f82585924864229554cb5c7200a6adc12a9f9cbfc362103d932ba2b7adb45"
EVAL_SHA = "e68e4977b32fbbe382eb0dca34c999e6138664a22a7f5b94fcb3b90b6d3b27ed"
CAL_COUNTS = {"gsm8k": 256, "humaneval": 20}
EVAL_COUNTS = {"gsm8k": 128, "humaneval": 128, "mbpp": 128, "chat": 80}
MODELS = {"qwen3_4b": 16, "llama31_8b": 10, "gemma4_12b": 16}
DIRECT = ("direct_stock_d0", "direct_d0", "direct_d1")
HIERARCHY = ("hier_d0", "hier_d1")
app = modal.App(APP_NAME)
controller_image = None
if modal.is_local():
    serve_image = serve_image.add_local_python_source("modal_b200")
    quant_image = quant_image.add_local_python_source("modal_b200")
    controller_image = modal.Image.debian_slim(python_version="3.12").add_local_python_source("modal_b200")
access_secret_name = os.environ.get("TINYML_MODEL_ACCESS_SECRET")
llama_secrets = [modal.Secret.from_name(access_secret_name, required_keys=["HF_TOKEN"])] if access_secret_name else []


def attempt_root(attempt: str) -> Path:
    if not attempt.startswith("attempt-") or not attempt.removeprefix("attempt-").isalnum():
        raise ValueError("Expected a matched-calibration attempt identifier")
    return ROOT / attempt


def manifests():
    from data import read_jsonl

    panels = []
    for path, expected_sha, counts in (
        (CALIBRATION, CAL_SHA, CAL_COUNTS), (EVALUATION, EVAL_SHA, EVAL_COUNTS),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
            raise ValueError(f"Unexpected manifest digest: {path}")
        rows = read_jsonl(path)
        if Counter(r["dataset"] for r in rows) != counts or len({r["prompt_id"] for r in rows}) != len(rows):
            raise ValueError(f"Unexpected or duplicated prompt IDs in {path}")
        panels.append(rows)
    calibration, evaluation = panels
    ids = [{r["prompt_id"] for r in rows} for rows in panels]
    text = [{" ".join(r["prompt"].split()) for r in rows} for rows in panels]
    if ids[0] & ids[1] or text[0] & text[1]:
        raise ValueError("q276 and the Standard panel overlap")
    return calibration, evaluation


def study_for(model):
    from config import load_study
    from sglang_engine.prepare import drafter_plan

    study = load_study(REMOTE / "study.matched-calibration-l40s.toml")
    spec = study["models"][model]
    study["models"] = {model: spec}
    study["transfer_block_size"] = MODELS[model]
    if model != "qwen3_4b":
        study["sglang"]["max_block_size"] = MODELS[model]
    study["sglang"]["checkpoints"] = {
        f"{model}/drafter/{precision}": drafter_plan(
            spec, model, precision, CHECKPOINTS / "tuned-transfer-v1",
        ).output
        for precision in ("int4", "int8")
    }
    return study


def gpu_id():
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], text=True,
    ).strip()
    if "\n" in gpu or not gpu.startswith("NVIDIA L40S, "):
        raise ValueError(f"Expected one L40S, got {gpu}")
    return gpu


def collect_rollouts(model, root):
    from data import format_prompt, read_jsonl, write_jsonl
    from sglang_engine.exp2_runner import _run_arm_subprocess, build_arm_study, table1_arms
    from sglang_engine.prepare import rollouts_from_records
    from sglang_engine.runtime import SGLangRuntime

    volume.reload()
    gpu_id()
    prompts, _ = manifests()
    destination = root / "rollouts.jsonl"
    if destination.is_file():
        if [row["prompt_id"] for row in read_jsonl(destination)] != [row["prompt_id"] for row in prompts]:
            raise ValueError(f"Invalid saved q276 rollouts for {model}")
        return

    install_sglang_plugin()
    study = study_for(model)
    arm = replace(table1_arms()["bf16"], block_size=MODELS[model])
    # A new timed directory keeps a retry from treating records on a prior GPU as this invocation.
    output = root / f"calibration-{uuid4().hex[:12]}"
    print(f"{model}: collecting {len(prompts)} BF16 rollouts in {output}", flush=True)
    try:
        records, _ = _run_arm_subprocess(arm, study, prompts, output, manifest_sha=CAL_SHA)
        serving_study, trial = build_arm_study(study, arm)
        runtime = SGLangRuntime(trial.experiment, serving_study)
        rows = rollouts_from_records(
            records, prompts, lambda p: runtime.encode(format_prompt(p), study["thinking"]), model,
        )
        if [row["prompt_id"] for row in rows] != [row["prompt_id"] for row in prompts]:
            raise ValueError(f"Incomplete or reordered q276 rollouts for {model}")
        prompt_tokens = {row["prompt_id"]: row["prompt_tokens"] for row in records}
        if any(len(row["prompt_ids"]) != prompt_tokens[row["prompt_id"]] for row in rows):
            raise ValueError(f"Rollout tokenizer lengths differ from serving for {model}")
        staging = output / "rollouts.jsonl"
        write_jsonl(staging, rows)
        staging.rename(destination)
        print(f"{model}: saved all {len(rows)} calibration sequences", flush=True)
    finally:
        volume.commit()


def check_export(path, expected_ids, rollout_sha):
    info = json.loads((path / "sglang_engine_prepare.json").read_text())
    if (
        info["calibration_sequences"] != len(expected_ids)
        or info["calibration_prompt_ids"] != expected_ids
        or info["calibration_file_sha256"] != rollout_sha
        or info["plan"]["scheme"] != "NVFP4A16"
        or info["plan"]["algorithm"] != "gptq"
        or info["plan"]["max_seq_length"] != 1024
    ):
        raise ValueError(f"Replica calibration provenance does not match for {path}")
    return info


def export_replica(model, root):
    import torch

    from data import read_jsonl
    from sglang_engine.prepare import replica_plan, run_replica
    from tools.engaging.head_variant import convert

    volume.reload()
    gpu_id()
    calibration, _ = manifests()
    ids = [r["prompt_id"] for r in calibration]
    rollouts = root / "rollouts.jsonl"
    if [row["prompt_id"] for row in read_jsonl(rollouts)] != ids:
        raise ValueError(f"Invalid q276 sequence order for {model}")
    rollout_sha = hashlib.sha256(rollouts.read_bytes()).hexdigest()
    spec = study_for(model)["models"][model]
    torch.set_num_threads(4)
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    plan = replica_plan(
        spec, model, "nvfp4", checkpoints, nvfp4_activations="bf16",
        calibration=str(rollouts), samples=len(ids), max_seq_length=1024,
        algorithm="gptq", tag="matched-q276",
    )
    parent = Path(plan.output)
    replica = checkpoints / "replica-q276-w8"
    try:
        if not parent.exists():
            staging = checkpoints / f"export-{uuid4().hex[:12]}"
            print(f"{model}: exporting NVFP4A16 GPTQ with {len(ids)} sequences", flush=True)
            run_replica(replace(plan, output=str(staging)))
            check_export(staging, ids, rollout_sha)
            staging.rename(parent)
            volume.commit()
        check_export(parent, ids, rollout_sha)
        if not replica.exists():
            convert(parent, replica)
        check_export(replica, ids, rollout_sha)
        print(f"{model}: verified q276 replica and W8 projection", flush=True)
    finally:
        volume.commit()


def measure(model, root):
    from data import read_jsonl, write_json
    from sglang_engine.exp2_runner import (
        _run_arm_subprocess, compare_trace_to_timed, select_smoke_prompts,
        summarize_hier_trace, table1_arms,
    )
    from sglang_engine.gemma_replica import SERVING, stage_replica
    from tools.engaging_stats import comparison

    volume.reload()
    gpu = gpu_id()
    calibration, panel = manifests()
    ids = [row["prompt_id"] for row in calibration]
    q276 = root / "checkpoints/replica-q276-w8"
    provenance = check_export(q276, ids, hashlib.sha256((root / "rollouts.jsonl").read_bytes()).hexdigest())
    replicas = {"q32": CHECKPOINTS / f"{model}-replica-tuned-transfer-w8", "q276": q276}
    studies = {}
    study = study_for(model)
    install_sglang_plugin()
    output = root / f"timing-{uuid4().hex[:12]}"
    print(f"{model}: same-card calibration comparison in {output}", flush=True)
    for calibration_name, checkpoint in replicas.items():
        if not (checkpoint / "head_variant.json").is_file():
            raise ValueError(f"Missing W8 replica: {checkpoint}")
        if calibration_name == "q32":
            info = json.loads((checkpoint / "sglang_engine_prepare.json").read_text())
            if info["calibration_sequences"] != 32:
                raise ValueError(f"Wrong 32-sequence checkpoint for {model}")
        if model == "gemma4_12b":
            serving = SERVING.with_name(f"{SERVING.name}-{calibration_name}")
            stage_replica(serving, checkpoint)
            checkpoint = serving
        configured = deepcopy(study)
        configured["sglang"]["checkpoints"][f"{model}/replica/nvfp4"] = str(checkpoint)
        studies[calibration_name] = configured

    arms = {name: replace(arm, block_size=MODELS[model]) for name, arm in table1_arms().items()}
    smoke = select_smoke_prompts(panel, "table1")
    timed, traces = {}, {}
    try:
        for name in HIERARCHY:
            arm = arms[name]
            dest = output / "smoke" / name
            trace = dest / "trace.jsonl"
            rows, _ = _run_arm_subprocess(
                arm, studies["q276"], smoke, dest, manifest_sha=EVAL_SHA, smoke=True, trace_path=trace,
            )
            result = summarize_hier_trace(rows, read_jsonl(trace), width=arm.buffer_cap, batched=False)
            if result["all"]["checks"] < 1:
                raise ValueError(f"No BF16 checks passed the smoke gate for {model}/{name}")
        print(f"{model}: both q276 policies passed smoke", flush=True)
        volume.commit()
        for name in DIRECT:
            timed[name], _ = _run_arm_subprocess(arms[name], study, panel, output / name, manifest_sha=EVAL_SHA)
            volume.commit()
        for name in HIERARCHY:
            arm = arms[name]
            order = ("q32", "q276") if name == "hier_d0" else ("q276", "q32")
            for variant in order:
                label = f"{name}_{variant}"
                timed[label], _ = _run_arm_subprocess(
                    arm, studies[variant], panel, output / label, manifest_sha=EVAL_SHA,
                )
                volume.commit()
        for name in HIERARCHY:
            arm = arms[name]
            for variant, config in studies.items():
                label = f"{name}_{variant}"
                dest = output / "traces" / label
                trace = dest / "trace.jsonl"
                rows, _ = _run_arm_subprocess(
                    arm, config, panel, dest, manifest_sha=EVAL_SHA, trace_path=trace,
                )
                replay = compare_trace_to_timed(timed[label], rows)
                if replay["mismatched_count"]:
                    raise ValueError(f"Trace does not reproduce {model}/{label}: {replay}")
                traces[label] = {
                    "replay": replay,
                    "acceptance": summarize_hier_trace(rows, read_jsonl(trace), width=arm.buffer_cap, batched=False),
                }
                volume.commit()
        pairs = [
            (f"{name}_{variant}", reference)
            for name, reference in (("hier_d0", "direct_stock_d0"), ("hier_d0", "direct_d0"), ("hier_d1", "direct_d1"))
            for variant in replicas
        ]
        pairs.extend((f"{name}_q276", f"{name}_q32") for name in HIERARCHY)
        summary = {
            "model": model, "gpu": gpu, "prompts": len(panel), "manifest_sha256": EVAL_SHA,
            "calibration_manifest_sha256": CAL_SHA, "q276_provenance": provenance,
            "paired": {f"{alt}_vs_{ref}": comparison(timed[ref], timed[alt]) for alt, ref in pairs},
            "traces": traces,
        }
        write_json(output / "summary.json", summary)
        print(f"{model}: verified summary saved at {output / 'summary.json'}", flush=True)
        return str(output / "summary.json")
    finally:
        volume.commit()


SERVING = dict(image=serve_image, gpu="L40S", cpu=8, memory=65536, volumes={str(STORAGE): volume})
QUANT = dict(image=quant_image, gpu="L40S", cpu=8, memory=65536, volumes={str(STORAGE): volume})


@app.function(**SERVING, timeout=60 * 60)
def rollout_public(model, root):
    collect_rollouts(model, root)


@app.function(**SERVING, timeout=60 * 60, secrets=llama_secrets)
def rollout_llama(model, root):
    collect_rollouts(model, root)


@app.function(**QUANT, timeout=3 * 60 * 60)
def export_public(model, root):
    export_replica(model, root)


@app.function(**QUANT, timeout=3 * 60 * 60, secrets=llama_secrets)
def export_llama(model, root):
    export_replica(model, root)


@app.function(**SERVING, timeout=5 * 60 * 60)
def measure_public(model, root):
    return measure(model, root)


@app.function(**SERVING, timeout=5 * 60 * 60, secrets=llama_secrets)
def measure_llama(model, root):
    return measure(model, root)


@app.function(image=controller_image, cpu=0.125, memory=512, timeout=10 * 60 * 60)
def run_model(model, root):
    root = Path(root) / model
    rollout, export, benchmark = (
        (rollout_llama, export_llama, measure_llama)
        if model == "llama31_8b" else (rollout_public, export_public, measure_public)
    )
    rollout.remote(model, root)
    export.remote(model, root)
    return benchmark.remote(model, root)


@app.function(image=controller_image, cpu=0.125, memory=512, timeout=11 * 60 * 60)
def run_suite(model: str = "all", attempt: str = ""):
    models = tuple(MODELS) if model == "all" else (model,)
    if any(name not in MODELS for name in models):
        raise ValueError(f"Choose one of {tuple(MODELS)} or all")
    root = attempt_root(attempt or f"attempt-{uuid4().hex[:12]}")
    print(f"Matched calibration artifacts: {root}", flush=True)
    calls = {name: run_model.spawn(name, str(root)) for name in models}
    results, failures = {}, {}
    for name, call in calls.items():
        try:
            results[name] = call.get()
        except Exception as error:
            failures[name] = repr(error)
    if failures:
        raise RuntimeError(f"Completed {results}; failed {failures}")
    return results
