#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch -p <cpu-partition>
#SBATCH --cpus-per-task=6
#SBATCH --mem=12G
#SBATCH -t 01:30:00
set -euo pipefail
state=$1
shift
cd "$state/repo"
module load apptainer/1.4.2
"${TINYML_PYTHON:-python}" -m tools.engaging.plus_quality --assets "$state/evalplus-assets" --out "$state/runs/$SLURM_JOB_ID/plus-quality-${SLURM_RESTART_COUNT:-0}" --image "$state/images/grade-python.sif" "$@"
