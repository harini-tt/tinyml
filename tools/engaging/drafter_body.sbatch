#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH -t 03:00:00
set -euo pipefail
state=$1
cd "${TINYML_STUDY_SOURCE:-$state/body-repo}"
module load apptainer/1.4.2
shopt -s nullglob
if [[ "$2" == grade ]]; then
 completed=("$state/runs/$3"/body-*/selection.json)
 test "${#completed[@]}" -eq 1
 exec "$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" -m tools.engaging.drafter_body --out "$(dirname "${completed[0]}")" --grade "$state/images/grade-python.sif"
fi
completed=("$state/draft-body"/pack-"$3"-*/body-packed.json)
test "${#completed[@]}" -eq 1
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
exec apptainer exec --cleanenv --nv -B "$state" "$state/images/serve.sif" python -m tools.engaging.drafter_body --out "$state/runs/$SLURM_JOB_ID/body-${SLURM_RESTART_COUNT:-0}" --replica "$state/variants/q276-lmhead-w8" --packed "$(dirname "${completed[0]}")"
