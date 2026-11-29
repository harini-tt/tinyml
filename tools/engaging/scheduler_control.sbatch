#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH -t 03:30:00
set -euo pipefail
state=$1
cd "${TINYML_STUDY_SOURCE:-$state/draft-head-repo}"
mode=$2
if [[ "$mode" == w8 ]]; then
 phase=confirmation
 rep="$state/variants/q276-lmhead-w8"
else
 phase=evaluation
 rep="$state/q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt"
fi
phase=${4:-$phase}
case "$phase" in evaluation|confirmation) ;; *) exit 2 ;; esac
module load apptainer/1.4.2
if [[ -n "${3:-}" ]]; then
 shopt -s nullglob
 complete=("$state/runs/$3"/scheduler-*/paired.json)
 test "${#complete[@]}" -eq 1
 exec "$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" -m tools.engaging.scheduler_control --precision "$mode" --phase "$phase" --grade "$state/images/grade-python.sif" --out "$(dirname "${complete[0]}")"
fi
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR="$APPTAINERENV_XDG_CACHE_HOME/tmp"
install -d -m 700 "$APPTAINERENV_TMPDIR"
exec apptainer exec --cleanenv --nv -B "$state" "$state/images/serve.sif" python -m tools.engaging.scheduler_control --replica "$rep" --precision "$mode" --phase "$phase" --out "$state/runs/$SLURM_JOB_ID/scheduler-${SLURM_RESTART_COUNT:-0}"
