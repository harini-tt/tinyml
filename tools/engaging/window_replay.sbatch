#!/bin/bash
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH -t 00:45:00
set -euo pipefail
state=$1
cd "${TINYML_STUDY_SOURCE:-$state/causal-repo}"
shopt -s nullglob
causal=("$state/runs/$2"/causal-*/causal-diagnostic.json)
adjud=("$state/fidelity/$3"/attempt-*/adjudication.json)
test "${#causal[@]}" -eq 1 && test "${#adjud[@]}" -eq 1
module load apptainer/1.4.2
export HF_HOME="$state/hf" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_HF_HOME="$HF_HOME" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_PYTHONPATH="$PYTHONPATH"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
args=(--causal "${causal[0]}" --adjudication "${adjud[0]}" --out "$state/runs/$SLURM_JOB_ID/window-${SLURM_RESTART_COUNT:-0}" --replica "$state/q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt")
apptainer exec --cleanenv --nv -B "$state" "$state/images/serve.sif" python -m tools.engaging.window_replay native "${args[@]}"
"$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" -m tools.engaging.window_replay hf "${args[@]}"
