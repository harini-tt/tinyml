#!/bin/bash
#SBATCH --cpus-per-task=6
#SBATCH --mem=36G
#SBATCH -t 00:22:00
set -euo pipefail
state=$1
cd "$state/repo"
module load apptainer/1.4.2
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin" APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME" "$state/runs/$SLURM_JOB_ID"
exec apptainer exec --cleanenv --nv -B "$state" "$state/images/serve.sif" python -m tools.engaging.hopper_fp8 "$state/runs/$SLURM_JOB_ID/hopper-fp8-${SLURM_RESTART_COUNT:-0}.json"
