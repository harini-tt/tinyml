#!/bin/sh
# tools/status.sh
#   List the Modal apps of this project that are still running, and how to stop one.
#   A job keeps running on Modal after its local `modal run` is killed.
cd "$(dirname "$0")/.." || exit 1
uv run --locked modal app list --env main --json 2>/dev/null | python3 -c '
import json, sys
live = [a for a in json.load(sys.stdin) if a.get("state") != "stopped"]
for a in live:
    print(a["app_id"], a["description"], "tasks", a["tasks"], "started", a["created_at"])
print(len(live), "running; stop one with: uv run --locked modal app stop -y APP_ID")
'
