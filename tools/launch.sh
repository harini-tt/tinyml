#!/bin/sh
# tools/launch.sh NAME GPU STUDY PLAN MANIFEST
#   Run one plan on a Modal GPU. Results land in runs/NAME on the Modal Volume and the
#   console log in .results/logs/NAME.log. Example:
#     uv run --locked python tools/hc.py plan direct_8b --study configs/study.sglang.a16.toml --trial direct:bf16::16:16:0
#     tools/launch.sh direct_8b B200 study.sglang.a16.toml direct_8b calibration
#   GPU is a Modal GPU type (B200, H200, H100, A100-80GB, L40S, A10G, L4).
#   STUDY is a study*.toml basename or path in configs/ or experiments/studies/.
#   PLAN is experiments/plans/PLAN.jsonl (made by tools/hc.py plan).
#   MANIFEST is data/manifests/MANIFEST.jsonl (calibration, evaluation, regime, regime40).
#
#   The job is detached: it keeps running on Modal if this machine sleeps or loses its
#   connection (without --detach Modal stops the app when the client disconnects). The
#   script then waits for runs/NAME/summary.json on the Volume, so it still ends when the
#   run does. The local log stops at a disconnect; tools/sync.sh NAME fetches the full
#   one. Stop a job with: uv run --locked modal app stop -y APP_ID (tools/status.sh).
cd "$(dirname "$0")/.." || exit 1
study=$3
if [ ! -f "$study" ]; then
  if [ -f "configs/$study" ]; then study="configs/$study"; else study="experiments/studies/$study"; fi
fi
[ -f "$study" ] || { echo "Study not found: $3" >&2; exit 1; }
mkdir -p runs .results/logs
[ -f "runs/$4.jsonl" ] || cp "experiments/plans/$4.jsonl" "runs/$4.jsonl" || exit 1
uv run --locked modal volume put --force tinyml-experiments "runs/$4.jsonl" "/runs/$4.jsonl" > /dev/null || exit 1
log=".results/logs/$1.log"
TINYML_GPU="$2" uv run --locked modal run --detach --env main scripts/modal_b200.py::serve --command "-m benchmarks.evaluate --study $study run --plan runs/$4.jsonl --manifest data/manifests/$5.jsonl --backend sglang --output runs/$1" > "$log" 2>&1
app=$(LC_ALL=C grep -ao 'ap-[A-Za-z0-9]*' "$log" | head -1)
if [ -z "$app" ]; then
  echo "$1: did not start: $(LC_ALL=C grep -a 'Error' "$log" | tail -1)"
  exit 1
fi
while :; do
  if uv run --locked modal volume ls tinyml-experiments "/runs/$1" 2>/dev/null | grep -q "summary.json"; then
    echo "$1: finished $(LC_ALL=C grep -aE '^\{"ok"' "$log" | tail -1)"
    exit 0
  fi
  state=$(uv run --locked modal app list --env main --json 2>/dev/null | python3 -c "
import json, sys
print(next((a['state'] for a in json.load(sys.stdin) if a['app_id'] == '$app'), 'unknown'))" 2>/dev/null)
  if [ "$state" = "stopped" ]; then
    sleep 20  # The summary can appear on the Volume a moment after the app stops.
    if uv run --locked modal volume ls tinyml-experiments "/runs/$1" 2>/dev/null | grep -q "summary.json"; then
      echo "$1: finished $(LC_ALL=C grep -aE '^\{"ok"' "$log" | tail -1)"
      exit 0
    fi
    echo "$1: the app stopped without finishing; see $log"
    exit 1
  fi
  sleep 60
done
