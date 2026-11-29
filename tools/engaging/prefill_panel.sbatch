#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 02:45:00
set -euo pipefail
state=$1
mode=$2
cd "$state/prefill-panel-repo"
shopt -s nullglob
py="$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python"
if [[ "$mode" == replay || "$mode" == grade ]];then
 panels=("$state/runs/$3"/short-prefill-*/paired.json)
 test "${#panels[@]}" -eq 1
 panel=$(dirname "${panels[0]}")
 if [[ "$mode" == grade ]];then
  module load apptainer/1.4.2
  exec "$py" -m tools.engaging.prefill_panel --grade "$state/images/grade-python.sif" --out "$panel"
 fi
 export HF_HOME="$state/hf" HF_HUB_OFFLINE=1
 exec "$py" -m tools.engaging.fidelity --prefill-panel --panel confirmation --run "$panel" --control-records "$panel/smoke-ordinary/smoke/bf16/records.jsonl" --out "$state/runs/$SLURM_JOB_ID/prefill-replay-${SLURM_RESTART_COUNT:-0}"
fi
test "$mode" == panel
pilot=("$state/runs/$3"/shared-prefill-*/prefill-results.json)
test "${#pilot[@]}" -eq 1
module load apptainer/1.4.2
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR="$APPTAINERENV_XDG_CACHE_HOME/tmp"
install -d -m 700 "$APPTAINERENV_TMPDIR"
exec apptainer exec --cleanenv --nv -B "$state" "$state/images/serve.sif" python -m tools.engaging.prefill_panel --replica "$state/q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt" --pilot "${pilot[0]}" --out "$state/runs/$SLURM_JOB_ID/short-prefill-${SLURM_RESTART_COUNT:-0}"
