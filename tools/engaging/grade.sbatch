#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch --partition=<cpu-partition>
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=05:00:00
set -euo pipefail
state=$(realpath "${1:?absolute scratch directory}")
run=$(realpath "${2:?completed timing run directory}")
panel=${3:?evaluation or confirmation}
module load apptainer/1.4.2
# Use the local system Python plus a CPU venv with numpy to orchestrate container launches.
# Start the orchestrator outside Apptainer so each sample can get its own namespace.
"${TINYML_GRADER_PYTHON:?path to Python 3.12 with numpy}" -m tools.engaging_grade \
    --run "$run" --panel "$panel" --image "$state/images/grade-python.sif"
