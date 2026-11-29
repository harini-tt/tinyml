#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
set -euo pipefail
state=$1
experiment="$state/matched-exposure"
cd "$state/repo"
module load apptainer/1.4.2
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR="$APPTAINERENV_XDG_CACHE_HOME/tmp"
install -d -m 700 "$APPTAINERENV_TMPDIR"
if [[ "$2" == pack ]]; then
 exec 9>"$experiment/pack.lock"
 flock -n 9
 for label in q427-math-matched q427-code-matched q427-math-full; do
  if [[ -f "$experiment/calibration-mix/checkpoints/$label/layout.json" ]]; then continue; fi
  apptainer exec --cleanenv --nv -B "$state" "$state/images/quant.sif" python -m tools.engaging.matched_calibration "$state/calibration-mix" "$experiment" --pack "$label"
 done
elif [[ "$2" == pilot ]]; then
 exec apptainer exec --cleanenv --nv -B "$state" "$state/images/serve.sif" python -m tools.engaging.mix_pilot --state "$experiment" --out "$state/runs/$SLURM_JOB_ID/matched-pilot-${SLURM_RESTART_COUNT:-0}"
else
 exit 2
fi
