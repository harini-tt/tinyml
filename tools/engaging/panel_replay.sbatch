#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=44G
#SBATCH -t 00:35:00
set -euo pipefail
state=$1
source_job=$2
cd "$state/repo"
src="$state/runs/$source_job"
test -s "$src/evaluation-0/paired.json"
export HF_HOME="$state/hf" HF_HUB_OFFLINE=1
"$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" -m tools.engaging.fidelity --control-records "$src/smoke/bf16/records.jsonl" --out "$state/fidelity/$SLURM_JOB_ID/attempt-${SLURM_RESTART_COUNT:-0}" --run "$src/evaluation-0" --panel evaluation
