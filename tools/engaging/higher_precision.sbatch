#!/bin/bash
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=58G
#SBATCH -t 00:45:00
set -euo pipefail
state=$1
shift
cd "$state/repo"
export HF_HOME="$state/hf" HF_HUB_OFFLINE=1
shopt -s nullglob
args=()
for job in "$@"; do
 files=("$state"/fidelity/"$job"/attempt-*/adjudication.json)
 test "${#files[@]}" -eq 1
 args+=("${files[0]}")
done
"$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" -m tools.engaging.higher_precision --out "$state/fidelity/$SLURM_JOB_ID/attempt-${SLURM_RESTART_COUNT:-0}" "${args[@]}"
