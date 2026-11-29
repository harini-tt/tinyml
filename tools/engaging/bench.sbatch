#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch --partition=<gpu-partition>
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
set -euo pipefail
state=${1:?absolute scratch directory}
replica=${2:?absolute replica directory}
panel=${3:-smoke}
rotation=${4:-0}
[[ "$panel" == smoke || "$panel" == evaluation || "$panel" == confirmation || "$panel" == timing || "$panel" == pilot || "$panel" == branches || "$panel" == trace ]]
module load apptainer/1.4.2
state=$(realpath "$state")
replica=$(realpath "$replica")
run="$state/runs/$SLURM_JOB_ID"
# Slurm can restart a preempted job on a different card under the same job ID.
# Keep incomplete records together and repeat the allocation-bound smoke.
if [[ ${SLURM_RESTART_COUNT:-0} -gt 0 && -d "$run" ]]; then
    archive="$state/preempted/$SLURM_JOB_ID/before-restart-$SLURM_RESTART_COUNT"
    mkdir -p "$(dirname "$archive")"
    [[ ! -e "$archive" ]]
    mv "$run" "$archive"
fi
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Slurm GPU assignment is missing}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR="$APPTAINERENV_XDG_CACHE_HOME/tmp"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME" "$run"
install -d -m 700 "$APPTAINERENV_TMPDIR"
runtime=(apptainer exec --cleanenv --nv -B "$PWD,$state,$replica" "$state/images/serve.sif" python -m)
invoke=("${runtime[@]}" tools.engaging_bench)
"${invoke[@]}" smoke --replica "$replica" --out "$run"
if [[ "$panel" == branches || "$panel" == pilot || "$panel" == trace ]]; then
    extra=()
    if [[ "$panel" == branches && -n "${5:-}" ]]; then extra+=(--source "$5"); fi
    "${runtime[@]}" "tools.engaging_$panel" --replica "$replica" --out "$run" "${extra[@]}"
elif [[ "$panel" != smoke ]]; then
    "${invoke[@]}" "$panel" --replica "$replica" --out "$run" --rotation "$rotation"
fi
