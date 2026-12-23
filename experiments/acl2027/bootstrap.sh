#!/usr/bin/env bash
# Single new, disposable Runpod L40S container. No account credentials are required.
set -euo pipefail
test -f experiments/acl2027/preflight.py
source experiments/acl2027/env.sh
mkdir -p "$STEVE_ENV_ROOT" runs
date -u
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv
test "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -Ec '^NVIDIA (L40S|RTX A6000)$')" = 1
test "$(nvidia-smi -L | wc -l)" = 1
df -h .
export DEBIAN_FRONTEND=noninteractive
apt-get -qq update
apt-get -yqq install --no-install-recommends git build-essential ninja-build libnuma1 curl cmake nasm pkg-config libssl-dev protobuf-compiler rsync ca-certificates python3.12-venv > runs/packages.log
command -v nvcc && nvcc -V
# Separate install and serving environments avoid the base image's PyTorch and site customizations.
if ! test -x "$STEVE_ENV_ROOT/installer/bin/uv"; then
  /usr/bin/python3.12 -m venv "$STEVE_ENV_ROOT/installer"
  "$STEVE_ENV_ROOT/installer/bin/pip" -q install uv==0.8.8
fi
uv="$STEVE_ENV_ROOT/installer/bin/uv"
export UV_LINK_MODE=hardlink UV_CACHE_DIR="$STEVE_ENV_ROOT/uv" UV_HTTP_TIMEOUT=240
export CARGO_BUILD_JOBS=6 CARGO_NET_RETRY=4
export CMAKE_BUILD_PARALLEL_LEVEL=6 MAX_JOBS=6
export HF_HUB_OFFLINE=0 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=40
if ! test -x "$STEVE_ENV_ROOT/venv/bin/python"; then
  "$uv" venv --python /usr/bin/python3.12 "$STEVE_ENV_ROOT/venv"
fi
"$uv" pip install --python "$STEVE_ENV_ROOT/installer/bin/python" 'huggingface_hub==1.33.0' aiohttp
touch /opt/steve/installer-ready
(
 if grep -q meta-llama acl-inputs/inputs.json; then
    echo "Llama target staged separately, checked at preflight"
 else
    "$STEVE_ENV_ROOT/installer/bin/python" -u -m experiments.acl2027.preflight --download
 fi
) >runs/target.log 2>&1 &
target_job=$!
if ! command -v cargo >/dev/null; then
  curl --proto '=https' --tlsv1.2 -fsSL --retry 3 https://sh.rustup.rs -o "$STEVE_ENV_ROOT/rustup.sh"
  sh "$STEVE_ENV_ROOT/rustup.sh" -y --no-modify-path --profile minimal --default-toolchain 1.92
fi
cargo --version
rustc --version
date -u
py="$STEVE_ENV_ROOT/venv/bin/python"
"$uv" pip install --python "$py" -r requirements-gpu.txt 'huggingface_hub==1.33.0' nvidia-ml-py >runs/install.log 2>&1 || { tail -80 runs/install.log; exit 1; }
"$uv" pip install --python "$py" --no-deps -e ./sglang_plugin
"$uv" pip freeze --python "$py" >runs/versions.txt
wait "$target_job" || { tail -25 runs/target.log; exit 1; }
tail -6 runs/target.log
date -u
df -h .
echo 'Environment ready. Verify data and run smoke tests before collecting benchmarks.'
