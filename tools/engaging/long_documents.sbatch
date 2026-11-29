#!/bin/bash
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH -t 02:05:00
set -euo pipefail
state=$1
cd "${TINYML_DOCUMENT_REPO:-$state/prefill-repo}"
shopt -s nullglob
assets="$state/long-document-assets"
if [[ "$2" == score ]];then
 complete=("$state/runs/$3"/documents-*/timing-ready.json)
 test "${#complete[@]}" -eq 1
 exec "${TINYML_PYTHON:-python}" -m tools.engaging.long_documents score --assets "$assets" --out "$(dirname "${complete[0]}")"
fi
prefix=documents
extra=()
if [[ "$2" == horizon ]]; then
  donefiles=("$state/runs/${TINYML_DOCUMENTS_JOB:?set TINYML_DOCUMENTS_JOB}"/documents-*/long-document-results.json)
  test "${#donefiles[@]}" -eq 1
  prefix=document-horizon
  extra+=(--horizon-source "${donefiles[0]}")
fi
pilot=("$state/runs/$3"/shared-prefill-*/prefill-results.json)
test "${#pilot[@]}" -eq 1
module load apptainer/1.4.2
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID" APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
exec apptainer exec --cleanenv --nv -B "$state" "$state/images/serve.sif" python -m tools.engaging.long_documents panel "${extra[@]}" --replica "$state/q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt" --out "$state/runs/$SLURM_JOB_ID/$prefix-${SLURM_RESTART_COUNT:-0}" --assets "$assets" --pilot "${pilot[0]}"
