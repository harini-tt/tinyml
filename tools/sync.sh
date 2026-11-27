#!/bin/sh
# tools/sync.sh RUN [RUN ...]
#   Download finished run directories from the Modal Volume into .results/RUN, where
#   tools/summarize.py reads them, and each run's full console log into
#   .results/logs/RUN.log (the job keeps a copy on the Volume, so the log is complete
#   even if this machine lost its connection while the job ran).
cd "$(dirname "$0")/.." || exit 1
mkdir -p .results/logs
for run in "$@"; do
  rm -rf ".results/$run"
  if uv run --locked modal volume get tinyml-experiments "/runs/$run" ".results/" >/dev/null 2>&1; then
    echo "$run: $(wc -l < ".results/$run/records.jsonl" | tr -d ' ') rows"
  else echo "$run: not on the Volume yet"; fi
  uv run --locked modal volume get --force tinyml-experiments "/logs/$run.log" ".results/logs/$run.log" >/dev/null 2>&1
done
