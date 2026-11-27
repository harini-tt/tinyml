#!/bin/sh
# tools/launch.sh NAME GPU STUDY PLAN MANIFEST
#   Run one plan on a Modal GPU. Results land in runs/NAME on the Modal Volume and the
#   console log in .results/logs/NAME.log. Example:
#     tools/launch.sh l40s_8b L40S study.hc.l40s-8b.toml l40s_8b_plan calibration
#   GPU is a Modal GPU type (B200, H200, H100, A100-80GB, L40S, A10G, L4).
#   STUDY is a study*.toml in the repository root or in experiments/studies/.
#   PLAN is experiments/plans/PLAN.jsonl (made by tools/hc.py plan).
#   MANIFEST is data/manifests/MANIFEST.jsonl (calibration, evaluation, regime, regime40).
set -e
cd "$(dirname "$0")/.."
[ -f "$3" ] || cp "experiments/studies/$3" "$3"
mkdir -p runs .results/logs
[ -f "runs/$4.jsonl" ] || cp "experiments/plans/$4.jsonl" "runs/$4.jsonl"
uv run --locked modal volume put --force tinyml-experiments "runs/$4.jsonl" "/runs/$4.jsonl" > /dev/null
TINYML_GPU="$2" uv run --locked modal run --env main modal_b200.py::serve --command "run.py --study $3 run --plan runs/$4.jsonl --manifest data/manifests/$5.jsonl --backend sglang --output runs/$1" > ".results/logs/$1.log" 2>&1
grep -E '^\{"ok"' ".results/logs/$1.log" | tail -1
