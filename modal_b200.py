"""Run the existing scripts on one Modal B200; see README for commands."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import modal

# One GPU of this type per job. Read on the launching machine, so another Modal GPU type
# is `TINYML_GPU=L40S modal run ...`; the default stays the B200 the study targets.
GPU = os.environ.get("TINYML_GPU", "B200")
LOCAL = Path(__file__).resolve().parent
REMOTE = Path("/root/tinyml")
STORAGE = Path("/storage")
volume = modal.Volume.from_name("tinyml-experiments", create_if_missing=True)

# Separate Apps let the hardware check run without building either ML image.
check_app = modal.App("tinyml-b200-check")
grade_app = modal.App("tinyml-humaneval")
serve_app = modal.App("tinyml-b200")
quant_app = modal.App("tinyml-quantize")


def with_source(image):
    # Upload code/config only. Environments, credentials, datasets and weights stay out.
    files = (
        "analysis.py", "config.py", "data.py", "decoding.py", "models.py", "onpolicy.py",
        "quant.py", "run.py", "torch_backend.py",
        *sorted(path.name for path in LOCAL.glob("study*.toml")),
    )
    for name in files:
        image = image.add_local_file(LOCAL / name, str(REMOTE / name))
    for name in ("sglang_engine", "sglang_plugin"):
        image = image.add_local_dir(
            LOCAL / name, str(REMOTE / name),
            # Also below the top level: a test run rewrites nested __pycache__ files,
            # and Modal aborts a launch when an uploaded file changes under it.
            ignore=["__pycache__", "*.pyc", ".DS_Store", "*.egg-info",
                    "**/__pycache__", "**/*.pyc", "**/.DS_Store", "**/*.egg-info"],
        )
    return image


# Modal reimports this module in every worker, including the bare hardware-check
# image. Only the local launcher needs repository files to define the ML images;
# remote workers use the image definitions already registered by Modal.
serve_image = quant_image = None
if modal.is_local():
    from sglang_engine import SOURCES

    base = (
        modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
        .entrypoint([])
        .apt_install("git", "build-essential", "ninja-build", "libnuma1")
        .env({"HF_HOME": str(STORAGE / "huggingface"), "PYTHONPATH": str(REMOTE)})
    )
    serve_image = with_source(
        # Match rust/rust-toolchain.toml at the pinned SGLang revision. Its
        # source build discovers and compiles native extensions with Cargo.
        base.apt_install("curl", "cmake", "nasm", "pkg-config", "libssl-dev", "protobuf-compiler")
        .dockerfile_commands("ENV PATH=/root/.cargo/bin:${PATH}")
        .run_commands(
            "curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs -o /tmp/rustup-init.sh",
            "sh /tmp/rustup-init.sh -y --no-modify-path --profile minimal --default-toolchain 1.92",
            "cargo --version && rustc --version",
        )
        .add_local_file(LOCAL / "requirements.txt", "/tmp/requirements.txt", copy=True)
        .add_local_file(LOCAL / "requirements-gpu.txt", "/tmp/requirements-gpu.txt", copy=True)
        .pip_install("uv==0.8.8")
        .run_commands(
            # Native build failures can exceed Modal's log rate limit. Keep the
            # compiler's final diagnostics visible instead of thousands of files.
            "uv pip install --system -r /tmp/requirements-gpu.txt "
            "> /tmp/sglang-install.log 2>&1 || "
            "{ tail -n 160 /tmp/sglang-install.log; exit 1; }",
        )
    )
    quant_image = with_source(
        # Git dev builds of compressed-tensors are versioned 0.20.2.devN, which sorts
        # below the >=0.20.2a2 that a dev build of llm-compressor requires. Nightly
        # builds version it 0.20.2a<date>, so the pinned pair resolves.
        base.env({"BUILD_TYPE": "nightly"}).uv_pip_install(
            *(
                f"{package} @ git+https://github.com/{SOURCES[source][0]}.git@{SOURCES[source][1]}"
                for package, source in (
                    ("llmcompressor", "llm-compressor"),
                    ("compressed-tensors", "compressed-tensors"),
                )
            ),
            "datasets", "huggingface_hub", "accelerate", "safetensors",
            uv_version="0.8.8",
        )
    )


def install_sglang_plugin():
    """Make sglang_plugin/ discoverable by SGLang (entry points need an installed dist).

    Editable, so the code is the copy uploaded with this job; inert unless a study sets
    TINYML_HIER_MODE through [sglang.extra_env].
    """
    subprocess.run(
        ["uv", "pip", "install", "--system", "--no-deps", "-e", str(REMOTE / "sglang_plugin")],
        check=True,
    )


def execute(command: str):
    """Run a Python script/module, preserving artifacts even if the command fails."""
    arguments = shlex.split(command)
    if not arguments or not (
        arguments[0] == "run.py"
        or (arguments[0] == "-m" and len(arguments) > 1
            and arguments[1] in {"sglang_engine.prepare", "sglang_engine.profile", "sglang_engine.runtime",
                                  "sglang_engine.divergence", "sglang_engine.gemm_bench"})
    ):
        raise ValueError("Use 'run.py ...' or '-m sglang_engine.{prepare,profile,runtime,divergence,gemm_bench} ...'")
    volume.reload()
    for name in ("data", "checkpoints", "runs", "results"):
        directory = STORAGE / name
        directory.mkdir(parents=True, exist_ok=True)
        link = REMOTE / name
        if not link.is_symlink():
            link.symlink_to(directory, target_is_directory=True)
    try:
        subprocess.run([sys.executable, "-u", *arguments], cwd=REMOTE, check=True)
    finally:
        volume.commit()


@check_app.function(image=modal.Image.debian_slim(python_version="3.12"), gpu=GPU, timeout=120)
def check():
    """Check GPU allocation and the driver; no models or experiment dependencies."""
    subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
        check=True,
    )


# Host RAM (MiB) sized for Qwen3-32B on the B200: 65.5 GB of BF16 weights pass through
# host memory while loading, and llm-compressor keeps the model on the CPU, onloading one
# layer at a time. GPUs under 80 GB only hold the 8B models and keep the original 64 GB.
SERVE_MEMORY, QUANT_MEMORY = (
    (131072, 262144) if GPU in {"B200", "H200", "H100", "A100-80GB"} else (65536, 65536)
)


@serve_app.function(
    image=serve_image, gpu=GPU, cpu=8, memory=SERVE_MEMORY,
    volumes={str(STORAGE): volume}, timeout=4 * 60 * 60, max_containers=1,
)
def serve(command: str):
    """Run a benchmark/profile command in the pinned SGLang environment."""
    install_sglang_plugin()
    execute(command)


@quant_app.function(
    image=quant_image, gpu=GPU, cpu=8, memory=QUANT_MEMORY,
    volumes={str(STORAGE): volume}, timeout=4 * 60 * 60, max_containers=1,
)
def quantize(command: str):
    """Prepare checkpoints in the separate llm-compressor environment."""
    execute(command)


def humaneval_program(problem: dict, completion: str) -> str:
    """The file that is executed: the prompt, the model's continuation, then the tests.

    Strict by design: the prompt asks for the continuation only (data.format_prompt), so
    a completion that repeats the signature or wraps itself in Markdown fails here.
    """
    return (
        problem["prompt"] + completion + "\n\n" + problem["test"]
        + f"\n\ncheck({problem['entry_point']})\n"
    )


@grade_app.function(
    image=modal.Image.debian_slim(python_version="3.12"),
    cpu=2, timeout=30 * 60, block_network=True,
)
def execute_humaneval(samples: list[dict], problems: list[dict], limit_s: float = 10.0):
    """Run generated code against its tests. Nothing else in this project executes it.

    Isolation: its own CPU container with no GPU, no Volume, no secrets and no network,
    so generated code can reach nothing but this throwaway container. Inputs and
    results travel as plain arguments and return values.
    """
    import tempfile

    by_task = {problem["task_id"]: problem for problem in problems}
    graded = []
    for sample in samples:
        program = humaneval_program(by_task[sample["task_id"]], sample["completion"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "program.py"
            path.write_text(program)
            try:
                done = subprocess.run(
                    [sys.executable, "-I", str(path)], cwd=directory,
                    capture_output=True, timeout=limit_s,
                )
                passed = done.returncode == 0
                detail = done.stderr.decode(errors="replace")[-300:]
            except subprocess.TimeoutExpired:
                passed, detail = False, "timeout"
        graded.append({**sample, "passed": passed, "detail": detail})
    return graded


@grade_app.local_entrypoint()
def grade_humaneval(export: str, output: str):
    """Grade `run.py export-humaneval` directories: --export DIR[,DIR...] --output FILE."""
    import json

    samples, problems = [], {}
    for directory in filter(None, export.split(",")):
        for name, sink in (("samples.jsonl", samples), ("problems.jsonl", None)):
            for line in (Path(directory) / name).read_text().splitlines():
                row = json.loads(line)
                if sink is None:
                    problems[row["task_id"]] = row
                else:
                    sink.append(row)
    graded = execute_humaneval.remote(samples, list(problems.values()))
    with Path(output).open("x") as stream:
        for row in graded:
            stream.write(json.dumps(row) + "\n")
    passed = sum(row["passed"] for row in graded)
    print(f"Graded {len(graded)} completions, {passed} passed -> {output}")

