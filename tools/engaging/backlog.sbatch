#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch -p <gpu-partition>
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
set -euo pipefail
state=$1
cd "${4:?isolated checkout}"
if [[ ${5:-} == grade ]]; then
 module load apptainer/1.4.2
 shopt -s nullglob
 matches=("$state/runs/$6"/backlog-*/summary.json)
 test "${#matches[@]}" -eq 1
 exec "${TINYML_PYTHON:-python}" -m tools.engaging.backlog --matched-w8 --base "$2" --variant "$3" --out "$(dirname "${matches[0]}")" --grade "$state/images/grade-python.sif"
fi
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
module load apptainer/1.4.2
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
extra=()
if [[ ${5:-} == matched-w8 ]]; then extra+=(--matched-w8); fi
apptainer exec --cleanenv --nv -B "$PWD,$state" "$state/images/serve.sif" python -m tools.engaging.backlog --base "${2:?base replica}" --variant "${3:?variant replica}" --out "$state/runs/$SLURM_JOB_ID/backlog-${SLURM_RESTART_COUNT:-0}" "${extra[@]}"
