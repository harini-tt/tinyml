# Source from the repository root after staging.
export STEVE_ENV_ROOT="${STEVE_ENV_ROOT:-/opt/steve}"
export PATH="$STEVE_ENV_ROOT/venv/bin:/root/.cargo/bin:/usr/local/cuda/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/sglang_plugin"
export HF_HOME="$STEVE_ENV_ROOT/hf"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CODE_VERSION="$(cat build.sha256)"
