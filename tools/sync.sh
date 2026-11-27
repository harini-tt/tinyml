#!/bin/sh
# tools/sync.sh RUN [RUN ...]
#   Download finished run directories from the Modal Volume into .results/RUN, where
#   tools/summarize.py and tools/analyze.py read them. Also fetched when they exist:
#   the run's full console log (.results/logs/RUN.log; the job keeps a copy on the
#   Volume, so it is complete even if this machine lost its connection) and its
#   per-verification trace (.results/traces/RUN.jsonl; runs made with
#   TINYML_HIER_TRACE=/storage/runs/traces/RUN.jsonl).
cd "$(dirname "$0")/.." || exit 1
mkdir -p .results/logs .results/traces
for run in "$@"; do
  rm -rf ".results/$run"
  if uv run --locked modal volume get tinyml-experiments "/runs/$run" ".results/" >/dev/null 2>&1; then
    echo "$run: $(wc -l < ".results/$run/records.jsonl" | tr -d ' ') rows"
  else echo "$run: not on the Volume yet"; fi
  uv run --locked modal volume get --force tinyml-experiments "/logs/$run.log" ".results/logs/$run.log" >/dev/null 2>&1
  uv run --locked modal volume get --force tinyml-experiments "/runs/traces/$run.jsonl" ".results/traces/$run.jsonl" >/dev/null 2>&1 \
    && echo "$run: trace with $(wc -l < ".results/traces/$run.jsonl" | tr -d ' ') verifications"
done
