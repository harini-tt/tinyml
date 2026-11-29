#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
set -euo pipefail
state=$1
mode=$2
cd "${TINYML_L4_SOURCE:-$state/l4-recovery-repo}"
export TINYML_BENCH_MODEL=qwen3_4b APPTAINERENV_TINYML_BENCH_MODEL=qwen3_4b HF_HOME="$state/hf" HF_HUB_OFFLINE=1
py="${TINYML_PYTHON:-python}"
orig="$state/runs/${TINYML_L4_ORIG_JOB:?set TINYML_L4_ORIG_JOB}/smoke"
if [[ "$mode" == oracle ]];then
 exec "$py" -m tools.engaging.l4_oracle --smoke "$orig" --out "$state/runs/$SLURM_JOB_ID/l4-oracle-${SLURM_RESTART_COUNT:-0}"
fi
if [[ "$mode" == grade || "$mode" == replay ]];then
 shopt -s nullglob
 panels=("$state/runs/$3"/l4-recovery-*/l4-panel-complete.json)
 test "${#panels[@]}" -eq 1
 src=$(dirname "${panels[0]}")
 if [[ "$mode" == grade ]];then
  module load apptainer/1.4.2
  exec "$py" -m tools.engaging_grade --run "$src/evaluation-0" --panel evaluation --image "$state/images/grade-python.sif"
 fi
 exec "$py" -m tools.engaging.fidelity --panel evaluation --run "$src/evaluation-0" --control-records "$src/smoke/bf16/records.jsonl" --out "$state/runs/$SLURM_JOB_ID/l4-recovered-replay-${SLURM_RESTART_COUNT:-0}"
fi
test "$mode" == panel
module load apptainer/1.4.2
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR
APPTAINERENV_TMPDIR=$(mktemp -d "/tmp/tinyml-l4-$SLURM_JOB_ID.XXXXXX")
trap 'rmdir "$APPTAINERENV_TMPDIR" 2>/dev/null || true' EXIT
apptainer exec --cleanenv --nv -B "$state,$APPTAINERENV_TMPDIR" "$state/images/serve.sif" python -m tools.engaging.l4_recovery --original-smoke "$orig" --replica "$state/model-scale/qwen3_4b/qwen3_4b-replica-nvfp4-a16-q276-rebuilt" --out "$state/runs/$SLURM_JOB_ID/l4-recovery-${SLURM_RESTART_COUNT:-0}"
