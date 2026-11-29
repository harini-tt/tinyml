#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch -p <gpu-partition>
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
set -euo pipefail
state=${1:?absolute scratch}
replica=${2:?checkpoint}
cd "$state/repo"
module load apptainer/1.4.2
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
# Classify the actual allocated SKU and time the projections on that exact device.
kernel="$state/hardware-panel-kernel-$SLURM_JOB_ID-attempt-${SLURM_RESTART_COUNT:-0}.json"
apptainer exec --cleanenv --nv -B "$PWD,$state" "$state/images/serve.sif" python -m tools.engaging_gemm "$kernel"
# Complete the six-method gate, then the original panel, in the same allocation.
exec bash tools/engaging/bench.sbatch "$state" "$replica" evaluation 0
