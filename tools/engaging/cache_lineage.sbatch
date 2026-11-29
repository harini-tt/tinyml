#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=68G
#SBATCH -t 00:50:00
set -euo pipefail
state=$1
cd "$state/cache-prime-repo"
shopt -s nullglob
src=("$state/runs/${TINYML_TRACE_ORDER_JOB:?set TINYML_TRACE_ORDER_JOB}"/trace-order-*/trace-order.json)
test "${#src[@]}" -eq 1
module load apptainer/1.4.2
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR="$APPTAINERENV_XDG_CACHE_HOME/tmp"
install -d -m 700 "$APPTAINERENV_TMPDIR"
exec apptainer exec --cleanenv --nv -B "$state" "$state/images/serve.sif" python -m tools.engaging.cache_lineage --source "$(dirname "${src[0]}")" --replica "$state/q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt" --out "$state/runs/$SLURM_JOB_ID/cache-prime-${SLURM_RESTART_COUNT:-0}"
