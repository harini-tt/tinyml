set -euo pipefail
source experiments/acl2027/env.sh
export UV_LINK_MODE=hardlink UV_CACHE_DIR="$STEVE_ENV_ROOT/uv" UV_HTTP_TIMEOUT=240
uv="$STEVE_ENV_ROOT/installer/bin/uv"
py="$STEVE_ENV_ROOT/venv/bin/python"
wheel=$(echo /opt/steve/uv/sdists-v9/git/d09ea84ad47e08ed/a3f0bff5babfe18d/sglang-*.whl)
echo "dda46753cd42874a5fa42436efa8d04023f6b5e306f8bff35ec28ca81b5e58c9  $wheel" | sha256sum -c -
"$uv" pip install --python "$py" -r requirements.txt "$wheel" 'huggingface_hub==1.33.0' nvidia-ml-py 'transformers==5.19.0'
"$uv" pip install --python "$py" --no-deps -e ./sglang_plugin
"$uv" pip freeze --python "$py" >runs/versions.txt
date -u
