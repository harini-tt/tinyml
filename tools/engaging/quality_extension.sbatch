#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=72G
#SBATCH -t 04:00:00
set -euo pipefail
state=$1
cd "${TINYML_STUDY_SOURCE:-$state/quality-repo}"
stage=$2
module load apptainer/1.4.2
export HF_HOME="$state/hf" HF_HUB_OFFLINE=1
python_bin="$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python"
image="$state/images/grade-python.sif"
if [[ "$stage" == lock ]]; then
 exec "$python_bin" -m tools.engaging.quality_extension lock --image "$image" --out "$state/runs/$SLURM_JOB_ID/extension-lock-${SLURM_RESTART_COUNT:-0}"
fi
shopt -s nullglob
locks=("$state/runs/$3"/extension-lock-*/lock.json)
test "${#locks[@]}" -eq 1
if [[ "$stage" == panel ]]; then
 export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
 export APPTAINERENV_HF_HOME="$HF_HOME" APPTAINERENV_HF_HUB_OFFLINE=1
 export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
 export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
 export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
 mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
 exec apptainer exec --cleanenv --nv -B "$PWD,$state" "$state/images/serve.sif" python -m tools.engaging.quality_extension panel --replica "$state/variants/q276-lmhead-w8" --lock "${locks[0]}" --out "$state/runs/$SLURM_JOB_ID/extension-panel-${SLURM_RESTART_COUNT:-0}"
fi
complete=("$state/runs/$4"/extension-panel-*/extension/paired.json)
test "${#complete[@]}" -eq 1
dir=$(dirname "${complete[0]}")
if [[ "$stage" == fidelity ]]; then
 cmp "${locks[0]}" "$dir/extension-lock.json"
 exec "$python_bin" -m tools.engaging.fidelity --run "$dir" --panel extension --control-records "$(dirname "$dir")/smoke/bf16/records.jsonl" --out "$state/fidelity/$SLURM_JOB_ID/attempt-${SLURM_RESTART_COUNT:-0}"
elif [[ "$stage" == grade ]]; then
 exec "$python_bin" -m tools.engaging.quality_extension grade --image "$image" --lock "${locks[0]}" --out "$(dirname "$dir")"
elif [[ "$stage" == expanded ]]; then
 exec "$python_bin" -m tools.engaging.plus_quality --assets "$state/evalplus-assets" --out "$state/runs/$SLURM_JOB_ID/plus-quality-${SLURM_RESTART_COUNT:-0}" --image "$image" --run optimized-extension extension "$dir"
fi
exit 2
