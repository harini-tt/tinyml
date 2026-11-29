#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch -p <cpu-partition>
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH -t 00:35:00
set -euo pipefail
state=$1
cd "$state/repo"
"${TINYML_REFERENCE_PYTHON:?Python with PyTorch and safetensors}" -m tools.engaging.head_variant \
 "$2" "$3"
