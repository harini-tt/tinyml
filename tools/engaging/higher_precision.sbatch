#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch -p <gpu-partition>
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
"${TINYML_PYTHON:-python}" -m tools.engaging.higher_precision --out "$state/fidelity/$SLURM_JOB_ID/attempt-${SLURM_RESTART_COUNT:-0}" "${args[@]}"
