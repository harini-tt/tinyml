#!/bin/bash
#SBATCH --cpus-per-task=7
#SBATCH --mem=75G
#SBATCH -t 03:30:00
set -euo pipefail
state=$1
cd "${TINYML_STUDY_SOURCE:-$state/body-repo}"
module load apptainer/1.4.2
shopt -s nullglob
if [[ "$2" == grade ]]; then
 decisions=("$state/runs/$3"/width-*/selection.json)
 test "${#decisions[@]}" -eq 1
 run=$(dirname "${decisions[0]}")
 if ! test -s "$run/paired.json";then
  python3 -c 'import json,sys; assert all(v["selected"]==16 for v in json.load(open(sys.argv[1])).values())' "${decisions[0]}"
  exit 0
 fi
 exec "$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" -m tools.engaging.scheduler_control --precision w8 --phase confirmation --out "$run" --grade "$state/images/grade-python.sif"
fi
body=("$state/runs/$2"/body-*/selection.json)
scheduler=("$state/runs/$3"/scheduler-*/selection.json)
packed=("$state/draft-body"/pack-"$4"-*/body-packed.json)
test "${#body[@]}" -eq 1 && test "${#scheduler[@]}" -eq 1 && test "${#packed[@]}" -eq 1 || exit 2
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
exec apptainer exec --cleanenv --nv -B "$state" "$state/images/serve.sif" python -m tools.engaging.block_width --out "$state/runs/$SLURM_JOB_ID/width-${SLURM_RESTART_COUNT:-0}" --replica "$state/variants/q276-lmhead-w8" --body "${body[0]}" --scheduler "${scheduler[0]}" --packed "$(dirname "${packed[0]}")"
