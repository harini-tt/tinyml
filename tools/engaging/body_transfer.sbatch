#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH -t 03:00:00
set -euo pipefail
state=$1
mode=$2
cd "$state/body-transfer-repo"
shopt -s nullglob
sch=("$state/runs/30808958"/scheduler-*/paired.json)
prior=("$state/runs/30803097"/body-*/paired.json)
pack=("$state/draft-body"/pack-30802852-*/body-packed.json)
test "${#sch[@]}-${#prior[@]}-${#pack[@]}" = "1-1-1"
common=(--replica "$state/variants/q276-lmhead-w8" --scheduler "$(dirname "${sch[0]}")" --body "$(dirname "${prior[0]}")" --packed "$(dirname "${pack[0]}")")
module load apptainer/1.4.2
if [[ "$mode" == grade ]];then
 donefiles=("$state/runs/$3"/body-transfer-*/selection.json)
 test "${#donefiles[@]}" -eq 1
 exec "$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" -m tools.engaging.body_transfer "${common[@]}" --out "$(dirname "${donefiles[0]}")" --grade "$state/images/grade-python.sif"
fi
test "$mode" == pilot
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR="$APPTAINERENV_XDG_CACHE_HOME/tmp"
install -d -m 700 "$APPTAINERENV_TMPDIR"
exec apptainer exec --cleanenv --nv -B "$state" "$state/images/serve.sif" python -m tools.engaging.body_transfer "${common[@]}" --out "$state/runs/$SLURM_JOB_ID/body-transfer-${SLURM_RESTART_COUNT:-0}"
