#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch -p <cpu-partition>
#SBATCH --cpus-per-task=6
#SBATCH --mem=12G
#SBATCH -t 01:35:00
set -euo pipefail
state=$1
prior=$2
name=$3
phase=$4
cd "$state/body-repo"
shopt -s nullglob
parents=("$state/runs/$prior"/"$name"-*/graded/paired.json)
test "${#parents[@]}" -eq 1
study=$(dirname "$(dirname "${parents[0]}")")
module load apptainer/1.4.2
exec "${TINYML_PYTHON:-python}" -m tools.engaging.plus_quality --variable-methods --assets "$state/evalplus-assets" --image "$state/images/grade-python.sif" --out "$state/runs/$SLURM_JOB_ID/plus-quality-${SLURM_RESTART_COUNT:-0}" --run "$name-$prior" "$phase" "$study"
