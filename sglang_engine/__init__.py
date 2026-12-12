"""SGLang engine for the hierarchical speculative-decoding study (one B200, batch one).

    prepare.py   quantized replica / drafter checkpoints in formats SGLang loads
    support.py   which precision runs on which kernel, and what is refused
    launch.py    server settings for the inner engine and the BF16 verifier
    client.py    request construction, response parsing, transports
    cycle.py     the hierarchical cycle; acceptance is `steve.verification.verify`
    runtime.py   `sglang_runtime(experiment, study) -> models.Runtime`
    profile.py   latency-vs-width measurements on the live servers
    buffer.py    pure selection of the buffer cap / block size from those measurements

STATUS: written on a machine without CUDA. Everything marked VERIFIED was derived from
the pinned sources below (file/line cited next to the code that relies on it) and the
pure logic is unit-tested with fake servers. Everything marked UNTESTED needs its first
run on the B200; `python -m sglang_engine.runtime --model ... --mode ...` prints the
launch plan for a configuration together with that list (runtime.UNTESTED).
"""

# Sources read while writing this package. Pin these on the GPU machine
# (requirements-gpu.txt); behaviour cited in comments is only claimed for these commits.
SOURCES = {
    "sglang": ("sgl-project/sglang", "a3f0bff5babfe18d3862e134449cd8fd11fcb84a"),
    "dflash": ("z-lab/dflash", "07ebd93db9f472af339b644bb70221ad8428328a"),
    "llm-compressor": ("vllm-project/llm-compressor", "18b10e2d7269e332c05eef4dda52adf74c08872e"),
    "compressed-tensors": (
        "vllm-project/compressed-tensors",
        "7be5968f0b64dfe73a189f0cf128f17c0a9c06ca",
    ),
    "modelopt": ("NVIDIA/Model-Optimizer", "719cb39fbcf0d2035b38763be9a4a364744e9c09"),
}

# Hugging Face revisions inspected (config.json / model card) on 2026-11-25 (32B: 2026-11-26).
CHECKPOINTS = {
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "z-lab/Qwen3-4B-DFlash-b16": "b74e3a329c4d963783143b1e970d95b002be72bd",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "z-lab/Qwen3-8B-DFlash-b16": "9b41424b7109f9c5413454f481b09a82b85333f4",
    "modal-labs/Qwen3.5-9B-DFlash": "28407c638832073e50f1aacd89e1d15a288b7b1c",
    "AICP-Labs/qwen3-32b-dflash-en-zh": "68ccc7fd27b104271321b179a2959c759dce5eef",
    "nvidia/Qwen3-8B-NVFP4": "ccd10a893cbca613259517c3efe08e151ddf2b8e",
    "AxionML/Qwen3.5-9B-NVFP4": "97aef92393f126bf649f310cd40861be8dad3279",
}



def checkpoint_source(source: str, revision: str | None) -> str:
    """Keep library-internal config reloads on the pinned snapshot in offline mode."""
    import os
    from pathlib import Path

    if os.environ.get("HF_HUB_OFFLINE", "").lower() not in {"1", "true", "yes", "on"} or Path(source).is_dir():
        return source
    from huggingface_hub import hf_hub_download

    config = hf_hub_download(source, "config.json", revision=revision, local_files_only=True)
    return str(Path(config).parent)
