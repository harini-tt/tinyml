#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
set -euo pipefail
state=$1
stage=$2
cd "$state/b200-activation-repo"
shopt -s nullglob
kernels=("$state"/blackwell-kernels-"$3"-attempt-*.json)
test "${#kernels[@]}" -eq 1
module load apptainer/1.4.2
if [[ $stage == grade ]];then
    found=("$state/runs/$4"/activation-*/development.json)
    test "${#found[@]}" -eq 1
    folder=$(dirname "${found[0]}")
    py="$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python"
    if "$py" -c 'import sys,json;sys.exit(0 if json.load(open(sys.argv[1]))["advance"] else 1)' "${found[0]}"; then
        export TINYML_GRADER_PYTHON="$py" PYTHONPATH="$PWD:$PWD/sglang_plugin"
        for label in base variant; do
            bash tools/engaging/grade.sbatch "$state" "$folder/fresh/$label/confirmation" confirmation
        done
    fi
    exit 0
fi
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR
APPTAINERENV_TMPDIR=$(mktemp -d "/tmp/tinyml-activation-$SLURM_JOB_ID.XXXXXX")
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
args=(--state "$state" --kernel "${kernels[0]}")
if [[ $stage == pack ]]; then
    image=quant
    mkdir -p "$state/blackwell-activation"
    exec 9>"$state/blackwell-activation/pack.lock"
    flock -n 9
elif [[ $stage == pilot ]];then
    image=serve
    export APPTAINERENV_TINYML_BENCH_B200_ACTIVATIONS=1 APPTAINERENV_TINYML_BENCH_B200_CUTEDSL=1
    args+=(--out "$state/runs/$SLURM_JOB_ID/activation-${SLURM_RESTART_COUNT:-0}")
else exit 2
fi
exec apptainer exec --cleanenv --nv -B "$state,$APPTAINERENV_TMPDIR" "$state/images/$image.sif" python -m tools.engaging.blackwell_activations "$stage" "${args[@]}"
