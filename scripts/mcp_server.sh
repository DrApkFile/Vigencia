#!/usr/bin/env bash
# Serves Vigencia's graph to an AI assistant through SelfGraph's own MCP server, over stdio.
# Read only and pinned to one namespace, so an assistant can query the graph but never change it.
# Run it while HydraDB is up (make site or make hydradb). VIGENCIA_MCP_NAMESPACE picks the graph:
# vigencia-site is the site's preloaded people; a pasted document lives in doc-<id>.
set -euo pipefail
cd "$(dirname "$0")/.."
token_file="${VIGENCIA_HYDRADB_DIR:-$HOME/.vigencia/hydradb}/auth-token"
SELFGRAPH_AUTH="$(tr -d '\n' < "$token_file")"
export SELFGRAPH_AUTH
exec "${VIGENCIA_PYTHON_BIN:-.venv/bin}/selfgraph" mcp \
  --store hydradb --uri bolt://127.0.0.1:7687 \
  --namespace "${VIGENCIA_MCP_NAMESPACE:-vigencia-site}" \
  --read-only --pin-namespace --tools core
