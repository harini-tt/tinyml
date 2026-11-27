#!/bin/sh
# tools/sync.sh RUN [RUN ...]
#   Download finished run directories from the Modal Volume into .results/RUN, where
#   tools/summarize.py reads them.
cd "$(dirname "$0")/.." || exit 1
mkdir -p .results
for run in "$@"; do
  rm -rf ".results/$run"
  if uv run --locked modal volume get tinyml-experiments "/runs/$run" ".results/" >/dev/null 2>&1; then
    echo "$run: $(wc -l < ".results/$run/records.jsonl" | tr -d ' ') rows"
  else echo "$run: not on the Volume yet"; fi
done
