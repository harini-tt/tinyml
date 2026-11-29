#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH -t 02:45:00
set -euo pipefail
state=$1
cd "${4:-$state/lanes-repo}"
rep="$state/variants/q276-lmhead-w8"
module load apptainer/1.4.2
if [[ "$2" == grade ]];then
 shopt -s nullglob
 found=("$state/runs/$3"/lanes-*/summary.json)
 test "${#found[@]}" -eq 1
 exec "$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" -m tools.engaging.batched_hierarchy --replica "$rep" --out "$(dirname "${found[0]}")" --grade "$state/images/grade-python.sif"
fi
test "$2" == pilot
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR="$APPTAINERENV_XDG_CACHE_HOME/tmp"
install -d -m 700 "$APPTAINERENV_TMPDIR"
exec apptainer exec --cleanenv --nv -B "$state" "$state/images/serve.sif" python -m tools.engaging.batched_hierarchy --replica "$rep" --out "$state/runs/$SLURM_JOB_ID/lanes-${SLURM_RESTART_COUNT:-0}"
