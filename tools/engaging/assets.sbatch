#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch --partition=<cpu-partition>
#SBATCH --mem=10G
#SBATCH --cpus-per-task=2
#SBATCH --time=03:00:00
set -euo pipefail
state=$(realpath "${1:?absolute scratch directory}")
module load apptainer/1.4.2
export APPTAINERENV_HF_HOME="$state/hf"
apptainer exec -B "$PWD,$state" "$state/images/serve.sif" env PYTHON=python sh scripts/download_models.sh --download
