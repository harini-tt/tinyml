#!/bin/sh
set -eu
cd "$(dirname "$0")"

case "${1:-}" in
  -h|--help) echo "Usage: ./setup.sh [--offline]  # install locked local dependencies using uv"; exit 0 ;;
  ""|--offline) ;;
  *) echo "Usage: ./setup.sh [--offline]" >&2; exit 2 ;;
esac
[ "$#" -le 1 ] || exit 2
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/" >&2; exit 1; }
uv sync --locked --inexact --group dev "$@"
echo "Ready. Preview with: bash reproduce.sh demo --dry-run"
echo "Live targets use paid Modal resources. Sign in once with: uv run --locked modal token new"
