"""Export model-specific tuned checkpoints and run the L40S transfer smoke gate."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import json
import os
import time

import modal

from modal_b200 import REMOTE, STORAGE, install_sglang_plugin, quant_image, serve_image, volume


MODELS = {"qwen3-4b": 16, "llama31-8b": 10, "gemma4-12b": 16}
ARMS = ("direct_stock_d0", "direct_d0", "hier_d0", "direct_d1", "hier_d1")
app = modal.App("tinyml-l40s-tuned-transfer")
access_secret_name = os.environ.get("TINYML_MODEL_ACCESS_SECRET")
controller_image = None
if modal.is_local():
    quant_image = quant_image.add_local_python_source("modal_b200")
    serve_image = serve_image.add_local_python_source("modal_b200")
    controller_image = modal.Image.debian_slim(python_version="3.12").add_local_python_source("modal_b200")


def study_path(model):
    if model not in MODELS:
        raise ValueError(f"Unknown transfer model {model}")
    return REMOTE / f"study.pilot-{model}-one-server-full-v1-s1.toml"


def export_paths(key):
    root = STORAGE / "checkpoints" / "sglang"
    return root / f"{key}-replica-nvfp4-a16-fourmodel-pilot", root / f"{key}-replica-tuned-transfer-w8"


def prepare_exports(model):
    import torch
    from config import load_study
    from sglang_engine.prepare import drafter_plan, run_drafter
    from tools.engaging.head_variant import convert

    torch.set_num_threads(4)
    study = load_study(study_path(model))
    (key, spec), = study["models"].items()
    parent, replica = export_paths(key)
    if not replica.exists():
        print(f"{model}: exporting W8 replica output projection", flush=True)
        convert(parent, replica)
        volume.commit()
    elif not (replica / "head_variant.json").is_file():
        raise ValueError(f"Incomplete replica export: {replica}")

    for precision in ("int4", "int8"):
        final_plan = drafter_plan(spec, key, precision, replica.parent / "tuned-transfer-v1")
        output = Path(final_plan.output)
        if (output / "sglang_engine_prepare.json").exists():
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise ValueError(f"Incomplete drafter export: {output}")
        print(f"{model}: exporting {precision} DFlash layers", flush=True)
        with TemporaryDirectory(dir=output.parent) as scratch:
            stage = Path(scratch) / output.name
            run_drafter(replace(final_plan, output=str(stage)))
            stage.rename(output)
        volume.commit()
    print(f"{model}: tuned exports complete", flush=True)


def prepare_smoke(model, smoke_only=True):
    from config import load_study
    from sglang_engine.exp2_runner import run_table1
    from sglang_engine.prepare import drafter_plan

    study = load_study(study_path(model))
    (key, _), = study["models"].items()
    _, replica = export_paths(key)
    study["max_seq_len"] = 1024
    study["max_new_tokens"] = 1024
    study["datasets"] = ["gsm8k", "humaneval", "mbpp", "chat"]
    study["sglang"]["max_total_tokens"] = 4160
    study["transfer_block_size"] = MODELS[model]
    checkpoints = study["sglang"]["checkpoints"]
    checkpoints[f"{key}/replica/nvfp4"] = str(replica)
    for precision in ("int4", "int8"):
        checkpoints[f"{key}/drafter/{precision}"] = drafter_plan(
            study["models"][key], key, precision, replica.parent / "tuned-transfer-v1"
        ).output
    if model == "gemma4-12b":
        from sglang_engine.gemma_replica import SERVING, stage_replica

        stage_replica(SERVING, replica)
        checkpoints[f"{key}/replica/nvfp4"] = str(SERVING)

    run_table1(
        study,
        STORAGE / "data/manifests/standard_v1.jsonl",
        STORAGE / "runs" / f"fourmodel-tuned-v1-{model}",
        selected_arms=list(ARMS),
        smoke_only=smoke_only,
    )


def launch_gpu(model, smoke_only):
    install_sglang_plugin()
    volume.reload()
    try:
        prepare_smoke(model, smoke_only)
    finally:
        volume.commit()


@app.function(image=quant_image, gpu="L40S", cpu=8, memory=65536,
              volumes={str(STORAGE): volume}, timeout=90 * 60)
def export(model: str):
    volume.reload()
    prepare_exports(model)


@app.function(image=serve_image, gpu="L40S", cpu=8, memory=65536,
              volumes={str(STORAGE): volume}, timeout=4 * 60 * 60)
def run_public(model: str, smoke_only: bool):
    if model == "llama31-8b":
        raise ValueError("Use the gated Llama runner")
    launch_gpu(model, smoke_only)


@app.function(image=serve_image, gpu="L40S", cpu=8, memory=65536,
              secrets=[modal.Secret.from_name(access_secret_name, required_keys=["HF_TOKEN"])] if access_secret_name else [],
              volumes={str(STORAGE): volume}, timeout=4 * 60 * 60)
def run_llama(smoke_only: bool):
    launch_gpu("llama31-8b", smoke_only)


@app.function(image=controller_image, cpu=1, memory=2048, timeout=6 * 60 * 60)
def transfer(model: str, smoke_only: bool = True):
    if model not in MODELS:
        raise ValueError(f"Unknown transfer model {model}")
    export.remote(model)
    if model == "llama31-8b":
        run_llama.remote(smoke_only)
    else:
        run_public.remote(model, smoke_only)


@app.function(image=controller_image, cpu=0.125, memory=512,
              volumes={str(STORAGE): volume}, timeout=6 * 60 * 60)
def qwen_after_smoke():
    """Continue the separately launched Qwen smoke without overlapping GPU jobs."""
    receipt = STORAGE / "runs/fourmodel-tuned-v1-qwen3-4b/smoke_summary.json"
    deadline = time.monotonic() + 30 * 60
    print("Waiting for the five-arm Qwen3-4B smoke receipt before allocating an L40S.", flush=True)
    while time.monotonic() < deadline:
        volume.reload()
        if receipt.is_file():
            arms = json.loads(receipt.read_text())
            if set(arms) != set(ARMS) or any(row["records"] != 6 for row in arms.values()):
                raise ValueError("Invalid tuned Qwen3-4B smoke receipt")
            print("Verified the smoke receipt. Starting the measured Qwen3-4B run.", flush=True)
            run_public.remote("qwen3-4b", False)
            return
        time.sleep(20)
    raise TimeoutError("The Qwen3-4B smoke receipt did not appear within 30 minutes")
