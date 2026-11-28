#!/bin/bash
#SBATCH --cpus-per-task=6
#SBATCH --mem=56G
#SBATCH -t 00:40:00
set -euo pipefail
state=$1
cd "${TINYML_AUDIT_REPO:-$state/repo}"
out="$state/fidelity/$SLURM_JOB_ID/attempt-${SLURM_RESTART_COUNT:-0}"
export HF_HOME="$state/hf" HF_HUB_OFFLINE=1
"$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" -m tools.engaging.adjudicate hf --run "$2" --panel "$3" --fidelity "$4" --out "$out"
module load apptainer/1.4.2
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$HF_HOME" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
apptainer exec --cleanenv --nv -B "$PWD,$state" "$state/images/serve.sif" python -m tools.engaging.adjudicate native --out "$out"
