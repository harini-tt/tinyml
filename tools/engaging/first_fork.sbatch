#!/bin/bash
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH -t 00:45:00
set -euo pipefail
state=$1
cd "$state/repo"
module load apptainer/1.4.2
if [[ "$2" == grade ]]; then
 shopt -s nullglob
 branches=("$state/runs/$3"/fork-*/branches.json)
 test "${#branches[@]}" -eq 1
 exec "$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" -m tools.engaging.first_fork grade --state "$state" --out "$(dirname "${branches[0]}")" --image "$state/images/grade-python.sif"
fi
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
exec apptainer exec --cleanenv --nv -B "$state" "$state/images/serve.sif" python -m tools.engaging.first_fork generate --state "$state" --gpu "$2" --out "$state/runs/$SLURM_JOB_ID/fork-${SLURM_RESTART_COUNT:-0}" --replica "$state/q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt"
