#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch -p <gpu-partition>
#SBATCH --gres=gpu:h200:1
#SBATCH -t 00:12:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
set -euo pipefail
state=$1
cd "$state/repo"
export HF_HOME="$state/hf" HF_HUB_OFFLINE=1
"${TINYML_REFERENCE_PYTHON:?existing Transformers and PyTorch interpreter}" -m tools.engaging.head_precision \
 "$state/q276-rebuild/q276-tokens.jsonl" "$state/head-precision-$SLURM_JOB_ID.json"
