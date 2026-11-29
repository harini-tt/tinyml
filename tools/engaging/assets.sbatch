#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch --partition=<cpu-partition>
#SBATCH --mem=10G
#SBATCH --cpus-per-task=2
#SBATCH --time=03:00:00
set -euo pipefail
state=$(realpath "${1:?absolute scratch directory}")
module load apptainer/1.4.2
export APPTAINERENV_HF_HOME="$state/hf"
apptainer exec -B "$PWD,$state" "$state/images/serve.sif" python - <<'PY'
from huggingface_hub import snapshot_download
from sglang_engine import CHECKPOINTS
for model in ("Qwen/Qwen3-8B", "z-lab/Qwen3-8B-DFlash-b16"):
    snapshot_download(model, revision=CHECKPOINTS[model],
                      allow_patterns=["*.json", "*.txt", "*.jinja", "*.py", "*.safetensors", "*.model"])
PY
