#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=72G
#SBATCH -t 02:30:00
set -euo pipefail
state=$1
cd "$state/fp4-repo"
parent="$state/q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt"
w8="$state/variants/q276-lmhead-w8"
w4="$state/variants/q276-lmhead-w4"
shopt -s nullglob
if [[ "$2" == pack ]]; then
 artifacts=("$state"/fp4-head-kernel-"$3"-attempt-*.json)
 test "${#artifacts[@]}" -eq 1
 python3 - "${artifacts[0]}" <<'PY'
import json,sys
a=json.load(open(sys.argv[1]))
v={r['rows']:r for r in a['results']}
assert v[15]['w8_over_w4']>=1 and v[16]['w8_over_w4']>=1.10 and max(v[k]['rms'] for k in v)<.012
PY
 if [[ -e "$w4" ]]; then
  test -s "$w4/head_variant.json"
 else
  "$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" -m tools.engaging.head_variant --precision nvfp4 "$parent" "$w4"
 fi
 cp "$w4/head_variant.json" "$state/fp4-head-export-$SLURM_JOB_ID.json"
 exit 0
fi
module load apptainer/1.4.2
export APPTAINERENV_TINYML_NVFP4_VOCAB=1
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin" APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
runner=(apptainer exec --cleanenv --nv -B "$PWD,$state" "$state/images/serve.sif" python -m)
out="$state/runs/$SLURM_JOB_ID"
if [[ "$2" == pilot ]]; then
 exec "${runner[@]}" tools.engaging.development head --base "$w8" --variant "$w4" --out "$out/w4-pilot-${SLURM_RESTART_COUNT:-0}"
elif [[ "$2" == confirm ]]; then
 pilots=("$state/runs/$3"/w4-pilot-*/paired.json)
 test "${#pilots[@]}" -eq 1
 python3 - "${pilots[0]}" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))['hier-exact']
assert x['all']['completion_time_speedup']['estimate']>=1.03 and min(x[k]['completion_time_speedup']['estimate'] for k in ('gsm8k','humaneval'))>=.95
PY
 exec "${runner[@]}" tools.engaging.confirm_variant --panel confirmation --base "$w8" --variant "$w4" --out "$out/confirmation-attempt-${SLURM_RESTART_COUNT:-0}"
fi
exit 2
