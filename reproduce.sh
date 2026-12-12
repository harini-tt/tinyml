#!/bin/sh
set -eu
cd "$(dirname "$0")"

usage='Usage: bash reproduce.sh [TARGET] [--dry-run] [--output NEW_DIRECTORY]

Paid Modal L40S inference (fresh accounts also build checkpoints):
  demo        12 Standard prompts, four methods, table and PNG
  main        464 prompts, BF16 and matched exact/lossy comparisons
  baselines   all 12 Standard methods
  accuracy    Standard + Untouched, including paid CPU code grading
  slack       matched DFlash and STEVE at ten slack values
  buffer      six caps, three policies
  batch       1/2/4/8 concurrent prompts, three slack settings
  precision   INT4/NVFP4/INT8 bodies with BF16 output projections
  profiling   BF16 and replica latency by verification width
  all         all supported Qwen3-8B studies (not four-model transfer or FP8)

Offline (no inference):
  figures     regenerate reports from saved measurements (default)
  models      historical four-model CSV to stdout

--dry-run previews without network, charges or writes. Paths are relative to the repo root.'

python="${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"
case "${1:-}" in
  help|-h|--help) echo "$usage"; exit 0 ;;
  demo|main|baselines|accuracy|slack|buffer|batch|precision|profiling|all|models)
    [ -x "$python" ] || { echo "Run bash setup.sh first." >&2; exit 1; }
    exec "$python" -m scripts.live "$@" ;;
  figures) shift ;;
esac
case "${1:-}" in
  -h|--help) echo "$usage"; exit 0 ;;
  --dry-run) [ "$#" -eq 1 ] || exit 2; echo "Offline: rebuild tables and figures from saved data."; exit 0 ;;
  --output) [ "$#" -eq 2 ] && [ -n "$2" ] || { echo "$usage" >&2; exit 2; } ;;
  "") [ "$#" -eq 0 ] || exit 2 ;;
  *) echo "$usage" >&2; exit 2 ;;
esac

[ -x "$python" ] || { echo "Run ./setup.sh first." >&2; exit 1; }
if [ "$#" -eq 0 ]; then
  mkdir -p results
  out=$(mktemp -d results/reproduction.XXXXXX)
else
  out=$2
  case "$out" in -*) echo "$usage" >&2; exit 2 ;; esac
  mkdir -p "$(dirname "$out")"
  mkdir "$out"
fi

echo "Rendering shipped measurements offline in $out"
"$python" -m analysis.generate_tables --output "$out/tables"
for table in "$out"/tables/*.csv; do
  cmp "results/reference/${table##*/}" "$table"
done
"$python" -m analysis.generate_figures --output "$out/figures"
echo "Reference tables match. See $out/tables and $out/figures."
