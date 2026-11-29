#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH -t 02:30:00
set -euo pipefail
state=${1:?state}
cd "${2:?source directory}"
precision=${3:?integer precision}
module load apptainer/1.4.2
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID" APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
apptainer exec --nv --cleanenv -B "$PWD,$state" "$state/images/quant.sif" python -m tools.engaging.middle_precision "$precision" "$state" "$state/nov29-middle/$precision"
