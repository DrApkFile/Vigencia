#!/usr/bin/env bash
# Starts HydraDB on a fresh store, waits for it, then serves the site on $PORT.
set -euo pipefail
cd "$(dirname "$0")/.."
folder="${VIGENCIA_HYDRADB_DIR:-$HOME/.vigencia/hydradb}"
# HydraDB 0.5.0's local store fails conditional writes after a restart on the same
# folder (docs/REALITY_SPIKES.md), so an old store is moved aside, never reused.
if [ -d "$folder/store" ] && [ -n "$(ls -A "$folder/store")" ]; then
  mv "$folder/store" "$folder/store-old-$(date +%s)"
fi
bash scripts/hydradb_node.sh &
for _ in $(seq 1 120); do
  if (exec 3<>/dev/tcp/127.0.0.1/7687) 2>/dev/null; then
    break
  fi
  sleep 0.5
done
exec "${VIGENCIA_PYTHON_BIN:-.venv/bin}/uvicorn" app.server:app --host 0.0.0.0 --port "${VIGENCIA_PORT:-7860}"
