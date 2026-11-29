#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH -t 03:00:00
set -euo pipefail
state=$1
mode=$2
shopt -s nullglob
study=${4:-body-transfer}
extra=()
case "$study" in
 body-transfer) scheduler_job=${TINYML_SCHEDULER_JOB:?set TINYML_SCHEDULER_JOB} ;;
 joint-prefill)
  scheduler_job=${TINYML_SCHEDULER_JOB:?set TINYML_SCHEDULER_JOB}
  original=("$state/runs/${TINYML_SHORT_PREFILL_JOB:?set TINYML_SHORT_PREFILL_JOB}"/short-prefill-*/graded/paired.json)
  test "${#original[@]}" -eq 1
  extra+=(--short-prefill "$(dirname "$(dirname "${original[0]}")")")
  ;;
 *) exit 2 ;;
esac
cd "$state/$study-repo"
sch=("$state/runs/$scheduler_job"/scheduler-*/paired.json)
prior=("$state/runs/${TINYML_BODY_JOB:?set TINYML_BODY_JOB}"/body-*/paired.json)
pack=("$state/draft-body"/pack-"${TINYML_DRAFT_PACK_JOB:?set TINYML_DRAFT_PACK_JOB}"-*/body-packed.json)
test "${#sch[@]}-${#prior[@]}-${#pack[@]}" = "1-1-1"
common=(--replica "$state/variants/q276-lmhead-w8" --scheduler "$(dirname "${sch[0]}")" --body "$(dirname "${prior[0]}")" --packed "$(dirname "${pack[0]}")")
module load apptainer/1.4.2
if [[ "$mode" == grade ]];then
 donefiles=("$state/runs/$3"/"$study"-*/selection.json)
 test "${#donefiles[@]}" -eq 1
 exec "${TINYML_PYTHON:-python}" -m tools.engaging.body_transfer "${common[@]}" "${extra[@]}" --out "$(dirname "${donefiles[0]}")" --grade "$state/images/grade-python.sif"
fi
test "$mode" == pilot
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR="$APPTAINERENV_XDG_CACHE_HOME/tmp"
install -d -m 700 "$APPTAINERENV_TMPDIR"
exec apptainer exec --cleanenv --nv -B "$state" "$state/images/serve.sif" python -m tools.engaging.body_transfer "${common[@]}" "${extra[@]}" --out "$state/runs/$SLURM_JOB_ID/$study-${SLURM_RESTART_COUNT:-0}"
