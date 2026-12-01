#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=72G
#SBATCH --time=05:55:00
set -euo pipefail
state=${1:?}
stage=${2:?}
archive=${3:?}
revision=${4:?}
test "$(git get-tar-commit-id < "$archive")" = "$revision"
cd "$stage"
sha256sum -c bundle.sha256
test -s models/complete.json
attempt="$stage/runs/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
mkdir -p "$stage/runs"
mkdir "$attempt" "$attempt/src"
tar -xf "$archive" -C "$attempt/src"
cd "$attempt/src"
mkdir -p checkpoints/sglang
draft="$state/draft-body/pack-30802852-1"
test -s "$draft/body-packed.json"
ln -s "$state/variants/q276-lmhead-w8" checkpoints/sglang/qwen3_8b-replica-nvfp4-a16-q276-lmhead-w8
ln -s "$draft/int4" checkpoints/sglang/qwen3_8b-drafter-int4
ln -s "$draft/int8" checkpoints/sglang/qwen3_8b-drafter-int8
study="$PWD/experiments/studies/study.exp2.l40s.toml"
cp "$stage/standard_v1.jsonl" "$attempt/input.jsonl"
printf '%s\n' "$revision" > "$attempt/source-revision"
cp "$stage/bundle.sha256" "$stage/models/complete.json" "$attempt/"
module load apptainer/1.4.2
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID" APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin" APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++
export APPTAINERENV_CUDA_HOME=/usr/local/cuda APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
runner=(apptainer exec --nv --cleanenv -B "$state" "$state/images/serve.sif")
"${runner[@]}" python -m tools.engaging.standard_offline_hub "$study" "$state/hf/hub" "$attempt/offline-hub"
export APPTAINERENV_HF_HUB_CACHE="$attempt/offline-hub"
exec "${runner[@]}" python -u -m tools.engaging.standard_middle --study "$study" --manifest "$attempt/input.jsonl" \
    --models "$stage/models" --out "$attempt/study"
