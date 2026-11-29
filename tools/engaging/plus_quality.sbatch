#!/bin/bash
#SBATCH -p mit_normal,mit_preemptable
#SBATCH --cpus-per-task=6
#SBATCH --mem=12G
#SBATCH -t 01:30:00
set -euo pipefail
state=$1
shift
cd "$state/repo"
module load apptainer/1.4.2
"$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" -m tools.engaging.plus_quality --assets "$state/evalplus-assets" --out "$state/runs/$SLURM_JOB_ID/plus-quality-${SLURM_RESTART_COUNT:-0}" --image "$state/images/grade-python.sif" "$@"
