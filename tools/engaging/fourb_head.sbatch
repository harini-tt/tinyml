#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
set -euo pipefail
state=$1
mode=$2
cd "$state/fourb-head-repo"
export TINYML_BENCH_MODEL=qwen3_4b APPTAINERENV_TINYML_BENCH_MODEL=qwen3_4b
loc="$state/model-scale/qwen3_4b"
base="$loc/qwen3_4b-replica-nvfp4-a16-q276-rebuilt"
w8="$loc/q276-lmhead-w8"
py="$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python"
if [[ "$mode" == pack ]]; then
 test -s "$loc/packed-layout.json"
 exec "$py" -m tools.engaging.head_variant "$base" "$w8"
fi
module load apptainer/1.4.2
if [[ "$mode" == grade ]]; then
 shopt -s nullglob
 for precision in stock w8; do
  dirs=("$state/runs/$3"/fourb-matched-*/"$precision"/paired.json)
  test "${#dirs[@]}" -eq 1
  "$py" -m tools.engaging.scheduler_control --precision "$precision" --phase evaluation --grade "$state/images/grade-python.sif" --out "$(dirname "${dirs[0]}")"
 done
 exit 0
fi
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR="$APPTAINERENV_XDG_CACHE_HOME/tmp"
install -d -m 700 "$APPTAINERENV_TMPDIR"
runtime=(apptainer exec --cleanenv --nv -B "$state" "$state/images/serve.sif" python -m)
if [[ "$mode" == pilot ]]; then
 exec "${runtime[@]}" tools.engaging.development head --base "$base" --variant "$w8" --out "$state/runs/$SLURM_JOB_ID/fourb-head-${SLURM_RESTART_COUNT:-0}"
fi
test "$mode" == confirm
out="$state/runs/$SLURM_JOB_ID/fourb-matched-${SLURM_RESTART_COUNT:-0}"
for precision in stock w8; do
 replica=$base
 if [[ "$precision" == w8 ]]; then replica=$w8; fi
 "${runtime[@]}" tools.engaging.scheduler_control --replica "$replica" --precision "$precision" --phase evaluation --out "$out/$precision"
done
