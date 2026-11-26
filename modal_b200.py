"""Run the existing scripts on one Modal B200; see README for commands."""

import shlex
import subprocess
import sys
from pathlib import Path

import modal

LOCAL = Path(__file__).resolve().parent
REMOTE = Path("/root/tinyml")
STORAGE = Path("/storage")
volume = modal.Volume.from_name("tinyml-experiments", create_if_missing=True)

# Separate Apps let the hardware check run without building either ML image.
check_app = modal.App("tinyml-b200-check")
serve_app = modal.App("tinyml-b200")
quant_app = modal.App("tinyml-quantize")


def with_source(image):
    # Upload code/config only. Environments, credentials, datasets and weights stay out.
    files = (
        "analysis.py", "config.py", "data.py", "decoding.py", "models.py", "onpolicy.py",
        "quant.py", "run.py", "torch_backend.py",
        "study.toml", "study.dev.toml", "study.sglang.toml",
    )
    for name in files:
        image = image.add_local_file(LOCAL / name, str(REMOTE / name))
    return image.add_local_dir(
        LOCAL / "sglang_engine", str(REMOTE / "sglang_engine"),
        ignore=["__pycache__", "*.pyc", ".DS_Store"],
    )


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
        base.uv_pip_install(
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


def execute(command: str):
    """Run a Python script/module, preserving artifacts even if the command fails."""
    arguments = shlex.split(command)
    if not arguments or not (
        arguments[0] == "run.py"
        or (arguments[0] == "-m" and len(arguments) > 1
            and arguments[1] in {"sglang_engine.prepare", "sglang_engine.profile", "sglang_engine.runtime"})
    ):
        raise ValueError("Use 'run.py ...' or '-m sglang_engine.{prepare,profile,runtime} ...'")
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


@check_app.function(image=modal.Image.debian_slim(python_version="3.12"), gpu="B200", timeout=120)
def check():
    """Check B200 allocation and the driver; no models or experiment dependencies."""
    subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
        check=True,
    )


@serve_app.function(
    image=serve_image, gpu="B200", cpu=8, memory=65536,
    volumes={str(STORAGE): volume}, timeout=4 * 60 * 60, max_containers=1,
)
def serve(command: str):
    """Run a benchmark/profile command in the pinned SGLang environment."""
    execute(command)


@quant_app.function(
    image=quant_image, gpu="B200", cpu=8, memory=65536,
    volumes={str(STORAGE): volume}, timeout=4 * 60 * 60, max_containers=1,
)
def quantize(command: str):
    """Prepare checkpoints in the separate llm-compressor environment."""
    execute(command)
