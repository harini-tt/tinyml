#!/bin/bash
#SBATCH --cpus-per-task=6
#SBATCH --mem=12G
#SBATCH -t 01:40:00
set -euo pipefail
state=$1
source_job=$2
phase=$3
shopt -s nullglob
matched=("$state/runs/$source_job"/confirmation-attempt-*/device-matched.json)
test "${#matched[@]}" -eq 1
pair=$(dirname "${matched[0]}")
for side in base variant; do test -s "$pair/$side/$phase/graded/paired.json"; done
exec bash "$state/repo/tools/engaging/plus_quality.sbatch" "$state" --run "base-$source_job" "$phase" "$pair/base/$phase" --run "variant-$source_job" "$phase" "$pair/variant/$phase"
