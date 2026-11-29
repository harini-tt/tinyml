#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch --partition=<cpu-partition>
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
set -euo pipefail
role=${1:?expected serve or quant}
state=${2:?absolute scratch directory}
[[ "$state" == /* && ( "$role" == serve || "$role" == quant ) ]]
module load apptainer/1.4.2
mkdir -p "$state/images" "$state/build" "$state/cache"
export APPTAINER_TMPDIR="$state/build" APPTAINER_CACHEDIR="$state/cache"
image="$state/images/$role.sif"
[[ ! -e "$image" ]]
tmp="$state/images/$role-$SLURM_JOB_ID.sif"
apptainer build --fakeroot --build-arg "role=$role" "$tmp" tools/engaging/environment.def
if [[ "$role" == serve ]]; then
    apptainer exec -B "$PWD" "$tmp" python -m pytest -q tests/test_analyze.py tests/test_sglang_plugin.py tests/test_engaging.py
else
    apptainer exec "$tmp" python -c 'import llmcompressor, compressed_tensors, datasets'
fi
mv "$tmp" "$image"
