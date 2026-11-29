#!/bin/bash
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --cpus-per-task=6
#SBATCH --mem=36G
#SBATCH -t 00:25:00
set -euo pipefail
state=$1
cd "$state/repo"
module load apptainer/1.4.2
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
apptainer exec --cleanenv --nv -B "$PWD,$state" "$state/images/serve.sif" python -m tools.engaging.fp4_head "${2:?replica directory}" "$state/fp4-head-kernel-$SLURM_JOB_ID-attempt-${SLURM_RESTART_COUNT:-0}.json"
