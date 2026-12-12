#!/bin/sh
# Shared by the local setup guide and the cluster asset job.
set -eu
cd "$(dirname "$0")/.."
python=${PYTHON:-${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python}
"$python" - "$@" <<'PY'
import argparse

from sglang_engine import CHECKPOINTS
from steve.config import load_study

parser = argparse.ArgumentParser(
    prog="scripts/download_models.sh", allow_abbrev=False,
    description="List pinned weights; no network access unless --download is set.",
)
parser.add_argument("--study", default="experiments/studies/study.exp2.l40s.toml")
parser.add_argument("--model", default="qwen3_8b")
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--download", action="store_true", help="Fetch the target and DFlash weights into the HF cache")
mode.add_argument("--dry-run", action="store_true", help="Only print the plan (default)")
args = parser.parse_args()
models = load_study(args.study)["models"]
if args.model not in models:
    parser.error(f"Unknown model; choose from {', '.join(models)}")
spec = models[args.model]
sources = {}
for role, key in (("target", "revision"), ("head", "head_revision")):
    name = spec.get(role)
    if not name:
        parser.error(f"Model has no {role} in this study")
    revision = spec.get(key)
    if revision in (None, "main"):
        revision = CHECKPOINTS.get(name)
    if not revision:
        parser.error(f"No pinned revision available for {name}")
    sources[name] = revision
    print(f"{role}: {name}@{revision}")

if args.download:
    from huggingface_hub import snapshot_download

    for name, revision in sources.items():
        snapshot_download(name, revision=revision, allow_patterns=[
            "*.json", "*.txt", "*.jinja", "*.py", "*.safetensors", "*.model"
        ])
else:
    print("Dry run. Pass --download to fetch weights.")
PY
