#!/usr/bin/env bash
# Starts HydraDB on a fresh store and serves the site on $PORT at once; the app waits for HydraDB.
set -euo pipefail
cd "$(dirname "$0")/.."
folder="${VIGENCIA_HYDRADB_DIR:-$HOME/.vigencia/hydradb}"
# HydraDB 0.5.0's local store fails conditional writes after a restart on the same
# folder (docs/REALITY_SPIKES.md), so an old store is moved aside, never reused.
if [ -d "$folder/store" ] && [ -n "$(ls -A "$folder/store")" ]; then
  mv "$folder/store" "$folder/store-old-$(date +%s)"
fi
# The web server starts at once and waits for HydraDB itself, so a visit that wakes the site gets a page.
bash scripts/hydradb_node.sh &
exec "${VIGENCIA_PYTHON_BIN:-.venv/bin}/uvicorn" app.server:app --host 0.0.0.0 --port "${VIGENCIA_PORT:-7860}"
