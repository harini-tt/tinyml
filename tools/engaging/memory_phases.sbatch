#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH -t 00:45:00
set -euo pipefail
state=$1
cd "${TINYML_MEMORY_SOURCE:-$state/memory-repo}"
module load apptainer/1.4.2
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR
APPTAINERENV_TMPDIR=$(mktemp -d "/tmp/tinyml-memory-$SLURM_JOB_ID.XXXXXX")
trap 'rmdir "$APPTAINERENV_TMPDIR" 2>/dev/null || true' EXIT
apptainer exec --cleanenv --nv -B "$state,$APPTAINERENV_TMPDIR" "$state/images/serve.sif" python -m tools.engaging.memory_phases --replica "$state/q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt" --out "$state/runs/$SLURM_JOB_ID/memory-${SLURM_RESTART_COUNT:-0}"
