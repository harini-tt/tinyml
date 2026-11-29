#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch --partition=<gpu-partition>
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
set -euo pipefail
stage=${1:?expected rollouts or pack}
state=$(realpath "${2:?absolute scratch directory}")
destination="$state/q276-rebuild"
case "$stage" in
    rollouts) image=serve;;
    pack) image=quant;;
    quant-smoke) image=quant; destination="$state/quant-preflight-$SLURM_JOB_ID";;
    *) exit 2;;
esac
module load apptainer/1.4.2
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Slurm GPU assignment is missing}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
apptainer exec --cleanenv --nv -B "$PWD,$state" "$state/images/$image.sif" python -m tools.engaging_replica "$stage" "$destination"
