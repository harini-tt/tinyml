#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH -t 00:25:00
set -euo pipefail
state=$1
cd "$state/subbyte-repo"
shopt -s nullglob
meta=("$state"/draft-body/pack-"${TINYML_DRAFT_PACK_JOB:?set TINYML_DRAFT_PACK_JOB}"-*/body-packed.json)
test "${#meta[@]}" -eq 1
py="${TINYML_PYTHON:-python}"
source=$("$py" -c 'import json,sys;from pathlib import Path;p=json.load(open(sys.argv[1]));print(Path(sys.argv[2])/"hf"/"hub"/("models--"+p["source"].replace("/","--"))/"snapshots"/p["revision"]/"model.safetensors")' "${meta[0]}" "$state")
test -f "$source"
module load apptainer/1.4.2
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin" APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
export APPTAINERENV_TRITON_CACHE_DIR="$APPTAINERENV_XDG_CACHE_HOME/triton" APPTAINERENV_TMPDIR="$APPTAINERENV_XDG_CACHE_HOME/tmp"
install -d -m 700 "$APPTAINERENV_TMPDIR" "$APPTAINERENV_TRITON_CACHE_DIR"
exec apptainer exec --cleanenv --nv -B "$state" "$state/images/serve.sif" python -m tools.engaging.subbyte_kernel --source "$source" --compressed "$(dirname "${meta[0]}")/int4" --out "$state/runs/$SLURM_JOB_ID/subbyte-${SLURM_RESTART_COUNT:-0}"
