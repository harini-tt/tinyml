#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:rtx_a6000:1
set -euo pipefail

state=${1:?Engaging study state directory}
archive=${2:?uncompressed git archive of the paper-suite commit}
manifest=${3:?path to the locked JSONL manifest}
command=${4:?smoke_gate, table1 or batch}
shift 4
revision=33f1b5582c176e47d38a50320111cd06d63aa4b5
case "$command" in
    smoke_gate|table1|batch) ;;
    *) echo "Unknown paper-suite command: $command" >&2; exit 2 ;;
esac
test "$(git get-tar-commit-id < "$archive")" = "$revision"
case "$(basename "$manifest")" in
    standard_v1.jsonl) expected=e68e4977b32fbbe382eb0dca34c999e6138664a22a7f5b94fcb3b90b6d3b27ed ;;
    quantcal_eval128.jsonl) expected=62e926ac7bdda8d4989533578802dfc8b19d6e99b8fcf8e760c693a478703a28 ;;
    untouched_v1.jsonl) expected=99fc0dd0f8a72045670663d73b72fe0b7c0d262ad4c4033432a258eeef309b06 ;;
    *) echo "Unrecognized paper manifest" >&2; exit 2 ;;
esac
digest=$(sha256sum "$manifest" | cut -d' ' -f1)
[[ "$digest" == "$expected" ]]

attempt="$state/runs/${SLURM_JOB_ID:?}/paper-${SLURM_RESTART_COUNT:-0}"
mkdir -p "$(dirname "$attempt")"
mkdir "$attempt"
mkdir "$attempt/src"
tar -xf "$archive" -C "$attempt/src"
cd "$attempt/src"
mkdir -p checkpoints/sglang
draft="$state/draft-body/pack-30802852-1"
test -s "$draft/body-packed.json"
link_model() {
    test -s "$1/config.json"
    ln -s "$1" "checkpoints/sglang/$2"
}
link_model "$state/q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt" qwen3_8b-replica-nvfp4-a16-q276-rebuilt
link_model "$state/variants/q276-lmhead-w8" qwen3_8b-replica-nvfp4-a16-q276-lmhead-w8
link_model "$draft/int4" qwen3_8b-drafter-int4
link_model "$draft/int8" qwen3_8b-drafter-int8
study="$attempt/study.a6000.toml"
sed 's/^hardware = "NVIDIA L40S"$/hardware = "NVIDIA RTX A6000"/' experiments/studies/study.exp2.l40s.toml > "$study"
grep -qx 'hardware = "NVIDIA RTX A6000"' "$study"
# Pin the literal bytes the engine will consume and keep the code/model receipts with each allocation.
cp "$manifest" "$attempt/input.jsonl"
( cd "$attempt"; sha256sum input.jsonl study.a6000.toml ) > "$attempt/inputs.sha256"
sha256sum "$archive" >> "$attempt/inputs.sha256"
test "$(sha256sum "$attempt/input.jsonl" | cut -d' ' -f1)" = "$digest"
printf '%s\n' "$revision" > "$attempt/source-revision"
module load apptainer/1.4.2
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin" APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++
export APPTAINERENV_CUDA_HOME=/usr/local/cuda APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
run=(apptainer exec --nv --cleanenv -B "$state" "$state/images/serve.sif")
cp "$(dirname "$archive")/offline_hub.py" "$attempt/"
sha256sum "$attempt/offline_hub.py" >> "$attempt/inputs.sha256"
"${run[@]}" python "$attempt/offline_hub.py" "$study" "$state/hf/hub" "$attempt/offline-hub"
export APPTAINERENV_HF_HUB_CACHE="$attempt/offline-hub"
"${run[@]}" python - "$attempt" <<'PY'
import json, sys
from pathlib import Path
import torch
if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA RTX A6000":
    raise SystemExit("This paper replication requires one RTX A6000")
p = torch.cuda.get_device_properties(0)
identity = dict(gpu=p.name, uuid=str(p.uuid), vram=p.total_memory, torch=str(torch.__version__), cuda=torch.version.cuda)
(Path(sys.argv[1])/"gpu.json").write_text(json.dumps(identity, indent=2)+"\n")
PY
launcher=(-m sglang_engine.exp2_runner)
if [[ "$command" == batch ]]; then
    cp "$(dirname "$archive")/batch_with_stock.py" "$attempt/"
    sha256sum "$attempt/batch_with_stock.py" >> "$attempt/inputs.sha256"
    launcher=("$attempt/batch_with_stock.py")
fi
exec "${run[@]}" python "${launcher[@]}" "$command" --study "$study" \
    --manifest "$attempt/input.jsonl" --output "$attempt/$command" "$@"
