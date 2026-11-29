#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH -t 02:45:00
set -euo pipefail
state=$1
mode=$2
shopt -s nullglob
study=${5:-arrival}
extra=()
case "$study" in
 arrival) ;;
 lanes-arrival)
  parent=("$state/runs/${TINYML_LANES_JOB:?set TINYML_LANES_JOB}"/lanes-*/summary.json)
  test "${#parent[@]}" -eq 1
  extra+=(--lanes-source "${parent[0]}")
  ;;
 burst)
  parent=("$state/runs/${TINYML_ARRIVAL_JOB:?set TINYML_ARRIVAL_JOB}"/arrival-*/results.json)
  service=("$state/runs/${TINYML_SCHEDULER_JOB:?set TINYML_SCHEDULER_JOB}"/scheduler-*/confirmation/hier-exact-matched-risk/method/records.jsonl)
  test "${#parent[@]}-${#service[@]}" = "1-1"
  extra+=(--burst-source "$(dirname "${parent[0]}")" --service-times "${service[0]}")
  ;;
 *) exit 2 ;;
esac
cd "${TINYML_ARRIVAL_SOURCE:-$state/$study-repo}"
source=("$state/runs/$3"/backlog-*/summary.json)
test "${#source[@]}" -eq 1
rep="$state/variants/q276-lmhead-w8"
module load apptainer/1.4.2
if [[ "$mode" == grade ]];then
 output=("$state/runs/$4"/"$study"-*/results.json)
 test "${#output[@]}" -eq 1
 exec "${TINYML_PYTHON:-python}" -m tools.engaging.arrival_load "${extra[@]}" --out "$(dirname "${output[0]}")" --replica "$rep" --backlog "${source[0]}" --grade "$state/images/grade-python.sif"
fi
test "$mode" == measure
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR
APPTAINERENV_TMPDIR=$(mktemp -d "/tmp/tinyml-arrival-$SLURM_JOB_ID.XXXXXX")
install -d -m 700 "$APPTAINERENV_XDG_CACHE_HOME"
exec apptainer exec --cleanenv --nv -B "$state,$APPTAINERENV_TMPDIR" "$state/images/serve.sif" python -m tools.engaging.arrival_load "${extra[@]}" --out "$state/runs/$SLURM_JOB_ID/$study-${SLURM_RESTART_COUNT:-0}" --backlog "${source[0]}" --replica "$rep"
