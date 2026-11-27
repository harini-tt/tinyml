#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
set -euo pipefail
stage=${1:?expected rollouts or pack}
state=$(realpath "${2:?absolute scratch directory}")
case "$stage" in rollouts) image=serve;; pack) image=quant;; *) exit 2;; esac
module load apptainer/1.4.2
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Slurm GPU assignment is missing}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
apptainer exec --nv -B "$PWD,$state" "$state/images/$image.sif" python -m tools.engaging_replica "$stage" "$state/q276-rebuild"
