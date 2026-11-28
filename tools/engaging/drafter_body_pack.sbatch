#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH -t 00:35:00
set -euo pipefail
state=$1
cd "$state/body-repo"
module load apptainer/1.4.2
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_SLURM_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
source_dir="$state/hf/hub/models--z-lab--Qwen3-8B-DFlash-b16/snapshots/9b41424b7109f9c5413454f481b09a82b85333f4"
apptainer exec --cleanenv -B "$state" "$state/images/quant.sif" python -m tools.engaging.drafter_body_pack --source "$source_dir" --out "$state/draft-body/pack-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
