"""Run the tuned q276 Llama stack on the team's untouched OOD panel."""

import hashlib
from collections import Counter
from uuid import uuid4

import modal

from modal_b200 import STORAGE, install_sglang_plugin, serve_image, volume
from modal_matched_calibration import attempt_root, check_export, gpu_id, llama_secrets, manifests, study_for


MANIFEST = STORAGE / "data/manifests/untouched_v1.jsonl"
MANIFEST_SHA = "99fc0dd0f8a72045670663d73b72fe0b7c0d262ad4c4033432a258eeef309b06"
COUNTS = {"svamp": 128, "bigcodebench": 128, "chat": 32, "translation": 32}
OUTPUT = STORAGE / "runs/llama-l40s-q276-ood-v1"
ARMS = ("direct_stock_d0", "direct_d0", "hier_d0", "direct_d1", "hier_d1")
app = modal.App("tinyml-llama-q276-ood")
if modal.is_local():
    serve_image = serve_image.add_local_python_source("modal_b200", "modal_matched_calibration")


@app.function(
    image=serve_image, gpu="L40S", cpu=8, memory=65536, secrets=llama_secrets,
    volumes={str(STORAGE): volume}, timeout=5 * 60 * 60, max_containers=1,
)
def benchmark(attempt: str):
    """Evaluate the Llama checkpoint from the specified calibration attempt."""
    from data import read_jsonl, write_json
    from sglang_engine.exp2_runner import run_table1
    from tools.engaging_stats import comparison

    source = attempt_root(attempt) / "llama31_8b"
    volume.reload()
    gpu = gpu_id()
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unexpected untouched OOD manifest digest")
    panel = read_jsonl(MANIFEST)
    ids = {row["prompt_id"] for row in panel}
    if len(ids) != len(panel) or Counter(row["dataset"] for row in panel) != COUNTS:
        raise ValueError("Unexpected OOD dataset counts or duplicate IDs")
    calibration, standard = manifests()
    calibration_ids = {row["prompt_id"] for row in calibration}
    calibration_prompts = {" ".join(row["prompt"].split()) for row in calibration}
    if ids & calibration_ids or any(
        " ".join(row["prompt"].split()) in calibration_prompts for row in panel
    ):
        raise ValueError("OOD evaluation overlaps q276 calibration")
    standard_ids = {row["prompt_id"] for row in standard}
    standard_prompts = {" ".join(row["prompt"].split()) for row in standard}
    overlap_ids = {
        row["prompt_id"] for row in panel
        if row["prompt_id"] in standard_ids or " ".join(row["prompt"].split()) in standard_prompts
    }
    if overlap_ids != {row["prompt_id"] for row in panel if row["dataset"] == "chat"}:
        raise ValueError("Unexpected overlap between untouched and Standard panels")

    checkpoint = source / "checkpoints/replica-q276-w8"
    rollout_hash = hashlib.sha256((source / "rollouts.jsonl").read_bytes()).hexdigest()
    check_export(checkpoint, [r["prompt_id"] for r in calibration], rollout_hash)
    study = study_for("llama31_8b")
    study["datasets"] = list(COUNTS)
    study["evaluation_per_dataset"] = COUNTS
    study["sglang"]["checkpoints"]["llama31_8b/replica/nvfp4"] = str(checkpoint)
    install_sglang_plugin()
    output = OUTPUT / f"attempt-{uuid4().hex[:12]}"
    print(f"Llama OOD artifacts: {output}", flush=True)
    try:
        summary = run_table1(study, MANIFEST, output, selected_arms=list(ARMS))
        for arm in ("hier_d0", "hier_d1"):
            replay = summary["trace_vs_timed"][arm]
            if replay["exact_match"] != len(panel) or replay["mismatched_count"]:
                raise ValueError(f"OOD replay differs from timed {arm}: {replay}")
        summary.update(gpu=gpu, replica_checkpoint=str(checkpoint.relative_to(STORAGE)))
        disjoint_records = {
            arm: [
                row for row in read_jsonl(output / arm / "records.jsonl")
                if row["prompt_id"] not in overlap_ids
            ]
            for arm in ARMS
        }
        if any(len(records) != len(panel) - len(overlap_ids) for records in disjoint_records.values()):
            raise ValueError("Incomplete results for prompts disjoint from Standard")
        summary["standard_overlap"] = {"chat": len(overlap_ids)}
        summary["paired_standard_disjoint"] = {
            f"{candidate}_vs_{reference}": comparison(
                disjoint_records[reference], disjoint_records[candidate]
            )
            for candidate, reference in (
                ("hier_d0", "direct_stock_d0"),
                ("hier_d0", "direct_d0"),
                ("hier_d1", "direct_d1"),
                ("direct_d0", "direct_stock_d0"),
            )
        }
        path = output / "verified-summary.json"
        write_json(path, summary)
        print(f"Llama OOD verified summary saved at {path}", flush=True)
        return str(path)
    finally:
        volume.commit()
