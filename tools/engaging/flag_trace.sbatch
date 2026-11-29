#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 00:40:00
set -euo pipefail
state=$1
cd "${TINYML_AUDIT_REPO:-$state/repo}"
shopt -s nullglob
donefiles=("$state"/fidelity/"$2"/attempt-*/adjudication.json)
test "${#donefiles[@]}" -eq 1
module load apptainer/1.4.2
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
apptainer exec --cleanenv --nv -B "$PWD,$state" "$state/images/serve.sif" python -m tools.engaging.flag_trace --adjudication "${donefiles[0]}" --prior "$3" --panel "$4" --replica "${5:-$state/q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt}" --out "$state/runs/$SLURM_JOB_ID/flag-trace-${SLURM_RESTART_COUNT:-0}"
