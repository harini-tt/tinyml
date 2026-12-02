"""Grade the completed matched-calibration Standard runs on isolated CPUs."""

import json
from uuid import uuid4

import modal

from modal_b200 import LOCAL, REMOTE, STORAGE, grade_app, volume
from modal_llama_quality import MANIFEST_SHA, grade_serial


RUNS = {
    "qwen3_4b": "timing-538d82d80fca",
    "llama31_8b": "timing-2af0b45bce58",
    "gemma4_12b": "timing-da7c038b8e60",
}
SOURCE = STORAGE / "runs/matched-calibration-l40s-v1/attempt-nov30q276v1"
RESULT = STORAGE / "results/q276-standard-quality-v1"
PAIRS = (("direct_d0", "hier_d0_q276"), ("direct_d1", "hier_d1_q276"))
ARMS = tuple(arm for pair in PAIRS for arm in pair)
app = modal.App("tinyml-q276-standard-quality").include(grade_app)
image = None
if modal.is_local():
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("numpy")
        .env({"PYTHONPATH": str(REMOTE)})
        .add_local_python_source("modal_b200", "modal_llama_quality", "config", "data")
        .add_local_file(LOCAL / "tools/engaging_stats.py", str(REMOTE / "tools/engaging_stats.py"))
    )


@app.function(image=image, cpu=0.25, memory=1024, volumes={str(STORAGE): volume}, timeout=3 * 60 * 60)
def grade():
    volume.reload()
    output = RESULT / f"attempt-{uuid4().hex[:12]}"
    output.mkdir(parents=True)
    print(f"Q276 grading artifacts: {output}", flush=True)
    manifest = STORAGE / "data/manifests/standard_v1.jsonl"
    for model, attempt in RUNS.items():
        run = SOURCE / model / attempt
        receipt = json.loads((run / "summary.json").read_text())
        if (
            receipt["model"] != model or receipt["manifest_sha256"] != MANIFEST_SHA
            or receipt["prompts"] != 464 or receipt["q276_provenance"]["calibration_sequences"] != 276
            or any(receipt["traces"][arm]["replay"]["exact_match"] != 464 for _, arm in PAIRS)
        ):
            raise ValueError(f"Incomplete matched-calibration measurements for {model}")
        print(f"Grading saved outputs for {model}", flush=True)
        report = grade_serial(manifest, run, ARMS, PAIRS)
        report["model"] = model
        report["source_run"] = str(run.relative_to(STORAGE))
        path = output / f"{model}.json"
        with path.open("x") as stream:
            json.dump(report, stream, indent=2)
        volume.commit()
        print(f"Q276 grades saved at {path}", flush=True)
    return str(output)
