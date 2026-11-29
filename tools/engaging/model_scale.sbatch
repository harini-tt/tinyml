#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=70G
#SBATCH -t 03:00:00
set -euo pipefail
state=$1
stage=$2
cd "${3:?isolated model-scale checkout}"
export TINYML_BENCH_MODEL=qwen3_4b APPTAINERENV_TINYML_BENCH_MODEL=qwen3_4b
target="$state/model-scale/qwen3_4b"
mkdir -p "$target"
if [[ "$stage" == assets ]]; then
 export HF_HOME="$state/hf" HF_HUB_DISABLE_TELEMETRY=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
 "$HOME/orcd/scratch/nlp-boolq-rlcr-nov21/env/bin/python" - "$target" <<'PY'
import json,sys
from pathlib import Path
from huggingface_hub import snapshot_download
from sglang_engine import CHECKPOINTS
from tools.engaging_bench import MODEL,TARGET,BASE,digest
from config import load_study
assert MODEL=="qwen3_4b"
f=Path(sys.argv[1])/"assets.json"
data={}
for model in (TARGET,load_study(BASE)["models"][MODEL]["head"]):
 rev=CHECKPOINTS[model]
 p=Path(snapshot_download(model,revision=rev,allow_patterns=["*.json","*.txt","*.jinja","*.py","*.safetensors","*.model"],max_workers=4))
 weights=sorted(p.glob("*.safetensors"))
 assert p.name==rev and weights
 if (p/"model.safetensors.index.json").exists():
  assert set(json.loads((p/"model.safetensors.index.json").read_text())["weight_map"].values())=={w.name for w in weights}
 data[model]={"revision":rev,"weights":{w.name:digest(w) for w in weights},"config_sha256":digest(p/"config.json")}
if f.exists() and json.loads(f.read_text())!=data:raise ValueError("Cached model bytes changed")
f.write_text(json.dumps(data,indent=2)+"\n")
print(data)
PY
 exit 0
fi
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/sglang_plugin"
export APPTAINERENV_HF_HOME="$state/hf" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}" APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_CC=/usr/bin/gcc APPTAINERENV_CXX=/usr/bin/g++ APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_XDG_CACHE_HOME="$state/runtime-cache/$SLURM_JOB_ID"
mkdir -p "$APPTAINERENV_XDG_CACHE_HOME"
module load apptainer/1.4.2
test -s "$target/assets.json"
replica="$target/qwen3_4b-replica-nvfp4-a16-q276-rebuilt"
if [[ "$stage" == evaluation ]]; then
 test -s "$target/packed-layout.json"
 exec bash tools/engaging/bench.sbatch "$state" "$replica" evaluation 0
fi
case "$stage" in
 rollouts) image=serve; marker=q276-tokens.jsonl;;
 pack) image=quant; marker=packed-layout.json; test -s "$target/q276-tokens.jsonl";;
 *) exit 2;;
esac
# Stage in a per-attempt directory. Only a validated marker publishes a complete stage.
exec 9>"$target/$stage.lock"
flock -n 9
test ! -e "$target/$marker" || exit 0
tmp="$target/$stage-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
mkdir "$tmp"
if [[ "$stage" == pack ]]; then
 for file in q276-tokens.jsonl bf16-smoke-passed.json; do ln -s "$target/$file" "$tmp/$file"; done
fi
apptainer exec --cleanenv --nv -B "$PWD,$state" "$state/images/$image.sif" python -m tools.engaging_replica "$stage" "$tmp"
test -s "$tmp/$marker"
if [[ "$stage" == rollouts ]]; then
 ln -sfn "$tmp/bf16-smoke-passed.json" "$target/bf16-smoke-passed.json"
else
 test -s "$tmp/$(basename "$replica")/sglang_engine_prepare.json"
 ln -sfn "$tmp/$(basename "$replica")" "$replica"
fi
ln -s "$tmp/$marker" "$target/$marker"
