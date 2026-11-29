#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch -p <gpu-partition>
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 02:30:00
set -euo pipefail
state=$1
stage=$2
cd "$state/repo"
dest="$state/calibration-mix"
mkdir -p "$dest"
exec 9>"$dest/$stage.lock"
flock -n 9
module load apptainer/1.4.2
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_SLURM_RESTART_COUNT="${SLURM_RESTART_COUNT:-0}"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
case "$stage" in rollout) image=serve;; pack) image=quant;; *) exit 2;; esac
runtime=(apptainer exec --cleanenv --nv -B "$PWD,$state" "$state/images/$image.sif" python -m tools.engaging.calibration_mix)
args=(--state "$state" --out "$dest" --lock "$state/calibration-mix-lock.json")
if [[ "$stage" == rollout ]]; then
  "${runtime[@]}" rollout "${args[@]}"
else
  for factor in q531-math q531-code q786-mixed q1043; do
    # A completed factor is atomically renamed only after corpus and packed-layout checks.
    test -s "$dest/checkpoints/$factor/layout.json" && continue
    "${runtime[@]}" pack "${args[@]}" --factor "$factor"
  done
fi
