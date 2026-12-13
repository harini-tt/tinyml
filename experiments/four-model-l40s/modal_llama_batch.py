"""Run the Llama L40S batch sweep with same-allocation controls and traces."""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from uuid import uuid4

import modal

from modal_b200 import REMOTE, STORAGE, install_sglang_plugin, serve_image, volume


BATCHES = (1, 2, 4, 8)
DELTAS = (0.0, 1.0)
MANIFEST_SHA = "e68e4977b32fbbe382eb0dca34c999e6138664a22a7f5b94fcb3b90b6d3b27ed"
RUN = STORAGE / "runs" / "llama-l40s-batch-v1"
app = modal.App("tinyml-llama-l40s-batch")
access_secret_name = os.environ.get("TINYML_MODEL_ACCESS_SECRET")
if modal.is_local():
    serve_image = serve_image.add_local_python_source("modal_b200")


def arm_pairs():
    for batch in BATCHES:
        yield batch, "exact", f"direct_w8_int8_d0_b{batch}", f"r3_hier_w8_int4_d0_b{batch}"
        yield batch, "relaxed", f"direct_w8_int8_d1_b{batch}", f"r4_hier_w8_int4_d1_b{batch}"


def summarize_pairs(directory: Path, summary: dict) -> list[dict]:
    from data import read_jsonl
    from tools.plot_exp2_mlsys import paired_batch_throughput_ratio

    comparisons = []
    if summary["panel_prompts"] != 256 or summary["batch_counts"] != dict.fromkeys(
        ("gsm8k", "humaneval", "mbpp", "chat"), 64
    ):
        raise ValueError("The batch panel differs from the team's Standard subset")
    for batch, policy, reference, candidate in arm_pairs():
        ref_rows = read_jsonl(directory / reference / "records.jsonl")
        cand_rows = read_jsonl(directory / candidate / "records.jsonl")
        ref_groups, cand_groups = (
            json.loads((directory / arm / "groups.json").read_text())
            for arm in (reference, candidate)
        )
        ids = [g["prompt_ids"] for g in ref_groups]
        if ids != [g["prompt_ids"] for g in cand_groups] or any(len(g) != batch for g in ids):
            raise ValueError(f"Batch membership differs for {candidate}")
        if len({pid for group in ids for pid in group}) != 256:
            raise ValueError(f"Missing or repeated batch prompts for {candidate}")
        replay = summary["trace_vs_timed"][candidate]
        traces = summary["traces"][candidate]
        direct = summary["metrics"][reference]
        comparisons.append({
            "batch_size": batch,
            "policy": policy,
            "reference": reference,
            "candidate": candidate,
            "speedup": paired_batch_throughput_ratio(ref_rows, ref_groups, cand_rows, cand_groups),
            "reference_accepted_per_check": {
                dataset: data["spec_num_correct_drafts"] / data["spec_verify_ct"]
                for dataset, data in direct.items()
            },
            "hierarchy_accepted_per_check": {
                dataset: traces[dataset]["accepted_per_check"] for dataset in direct
            },
            "trace_vs_timed": replay,
            "peak_lanes": traces["peak_lanes"],
        })
    return comparisons


@app.function(
    image=serve_image,
    gpu="L40S",
    cpu=8,
    memory=65536,
    secrets=[modal.Secret.from_name(access_secret_name, required_keys=["HF_TOKEN"])] if access_secret_name else [],
    volumes={str(STORAGE): volume},
    timeout=4 * 60 * 60,
    max_containers=1,
)
def sweep(smoke_only: bool = False):
    from sglang_engine.exp2_runner import run_batch

    volume.reload()
    manifest = STORAGE / "data/manifests/standard_v1.jsonl"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unexpected Standard manifest digest")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    if "\n" in gpu or not gpu.startswith("NVIDIA L40S, "):
        raise ValueError(f"Expected one L40S, got {gpu}")

    directory = RUN / f"attempt-{uuid4().hex[:12]}"
    print(f"Llama batch artifacts: {directory}", flush=True)
    install_sglang_plugin()
    arms = [arm for *_, ref, candidate in arm_pairs() for arm in (ref, candidate)]
    try:
        summary = run_batch(
            REMOTE / "study.llama-batch-l40s.toml",
            manifest,
            directory,
            batch_sizes=BATCHES,
            deltas=DELTAS,
            selected_arms=arms,
            smoke_only=smoke_only,
        )
        if not smoke_only:
            report = {
                "gpu": gpu, "attempt": directory.name, "manifest_sha256": MANIFEST_SHA,
                "panel_prompts": summary["panel_prompts"], "comparisons": summarize_pairs(directory, summary),
            }
            with (directory / "paired-summary.json").open("x") as stream:
                json.dump(report, stream, indent=2)
            print(f"Llama batch report saved at {directory / 'paired-summary.json'}", flush=True)
    finally:
        volume.commit()
