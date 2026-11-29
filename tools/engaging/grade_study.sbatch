#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch -p <cpu-partition>
#SBATCH --mem=6G
#SBATCH --cpus-per-task=2
#SBATCH -t 02:00:00
set -euo pipefail
state=$1
study=$2
prior=$3
cd "${4:?isolated checkout}"
module load apptainer/1.4.2
"${TINYML_GRADER_PYTHON:?Python with numpy}" -m tools.engaging.grade_study "$study" "$state/runs/$prior" "$state/images/grade-python.sif"
