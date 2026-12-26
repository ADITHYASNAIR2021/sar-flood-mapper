#!/usr/bin/env bash
# Start the SAR Flood Mapper web app (macOS / Linux). Run: bash demo/run_demo.sh  -> http://127.0.0.1:7860 (opens when ready)
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { PY=python3; echo "No .venv found; install first: pip install -r app/requirements.txt"; }
export FLOOD_OPEN_BROWSER=1
# local use only: also accept whole scenes, not just 512 x 512 images
export FLOOD_MAX_SIDE="${FLOOD_MAX_SIDE:-8192}" FLOOD_MAX_MB="${FLOOD_MAX_MB:-600}"
exec "$PY" "$ROOT/app/demo.py"
