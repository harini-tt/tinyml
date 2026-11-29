#!/bin/bash
#SBATCH --cpus-per-task=6
#SBATCH --mem=75G
#SBATCH -t 00:40:00
set -euo pipefail
state=$1
cd "$state/replay-shapes-repo"
export HF_HOME="$state/hf" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD:$PWD/sglang_plugin"
shopt -s nullglob
adjud=("$state/fidelity/$2"/attempt-*/adjudication.json)
panel=("$state/runs/$3"/extension-panel-*/extension/paired.json)
test "${#adjud[@]}-${#panel[@]}" = "1-1"
exec "$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" -m tools.engaging.replay_shapes --out "$state/fidelity/$SLURM_JOB_ID/attempt-${SLURM_RESTART_COUNT:-0}" --adjudication "${adjud[0]}" --run "$(dirname "${panel[0]}")"
