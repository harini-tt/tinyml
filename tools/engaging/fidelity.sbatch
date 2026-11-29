#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch -p <gpu-partition>
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH -t 00:40:00
set -euo pipefail
state=$1
cd "$state/repo"
export HF_HOME="$state/hf" HF_HUB_OFFLINE=1
out="$state/fidelity/$SLURM_JOB_ID/attempt-${SLURM_RESTART_COUNT:-0}"
args=(--control-records "$state/q276-rebuild/bf16-smoke/records.jsonl" --out "$out")
if [[ $# -gt 1 ]]; then args+=(--run "$2" --panel "$3"); fi
"${TINYML_REFERENCE_PYTHON:?existing Transformers and PyTorch interpreter}" -m tools.engaging.fidelity "${args[@]}"
