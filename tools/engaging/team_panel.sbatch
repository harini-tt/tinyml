#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 04:30:00
set -euo pipefail
state=${1:?scratch}
cd "${2:?source checkout}"
suite=${3:?suite}
model=${4:?model}
case "$model" in
    qwen3_8b) parent="$state/q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt" ;;
    qwen3_4b) parent="$state/model-scale/qwen3_4b/pack-30800981-0/qwen3_4b-replica-nvfp4-a16-q276-rebuilt" ;;
    *) exit 2 ;;
esac
module load apptainer/1.4.2
export APPTAINERENV_TINYML_BENCH_MODEL="$model" APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
if [[ "$suite" = quarter-gap ]]; then
    exec apptainer exec --nv --cleanenv -B "$PWD,$state" "$state/images/serve.sif" python -m tools.engaging.quarter_gap_probe "$parent" "$state/runs/$SLURM_JOB_ID/quarter-gap-${SLURM_RESTART_COUNT:-0}"
fi
apptainer exec --nv --cleanenv -B "$PWD,$state" "$state/images/serve.sif" python -m tools.engaging.team_panel "$suite" "$state" "$parent" "$state/runs/$SLURM_JOB_ID/$suite-${SLURM_RESTART_COUNT:-0}" "${@:5}"
