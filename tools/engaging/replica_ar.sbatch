#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH -t 02:25:00
set -euo pipefail
state=$1
cd "${TINYML_STUDY_SOURCE:-$state/repo}"
module load apptainer/1.4.2
if [[ -n "${2:-}" ]]; then
 shopt -s nullglob
 folders=("$state/runs/$2"/replica-ar-*/paired.json)
 test "${#folders[@]}" -eq 1
 exec "$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" -m tools.engaging.replica_ar --grade "$state/images/grade-python.sif" --out "$(dirname "${folders[0]}")"
fi
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR="$APPTAINERENV_XDG_CACHE_HOME/tmp"
install -d -m 700 "$APPTAINERENV_TMPDIR"
exec apptainer exec --cleanenv --nv -B "$PWD,$state" "$state/images/serve.sif" python -m tools.engaging.replica_ar --replica "$state/q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt" --out "$state/runs/$SLURM_JOB_ID/replica-ar-${SLURM_RESTART_COUNT:-0}"
