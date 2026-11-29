#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=44G
#SBATCH -t 01:00:00
set -euo pipefail
state=$1
cd "$state/fourb-repo"
source_run="$state/runs/$2"
test -s "$source_run/evaluation-0/paired.json"
export HF_HOME="$state/hf" HF_HUB_OFFLINE=1 TINYML_BENCH_MODEL=qwen3_4b
"$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" -m tools.engaging.fidelity \
 --control-records "$source_run/smoke/bf16/records.jsonl" --out "$state/fidelity/$SLURM_JOB_ID/attempt-${SLURM_RESTART_COUNT:-0}" \
 --run "$source_run/evaluation-0" --panel evaluation
