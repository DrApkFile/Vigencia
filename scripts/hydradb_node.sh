#!/usr/bin/env bash
set -euo pipefail
folder="${VIGENCIA_HYDRADB_DIR:-$HOME/.vigencia/hydradb}"
port="${VIGENCIA_HYDRADB_PORT:-7687}"
mkdir -p "$folder/store" "$folder/cache"
if [ ! -s "$folder/auth-token" ]; then
  umask 077
  head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$folder/auth-token"
fi
export CLOUD_PROVIDER=local GRAPH_ALLOW_PLAINTEXT=true GRAPH_NODE_LOG="${GRAPH_NODE_LOG:-warn}" RUST_MIN_STACK=33554432
export LOCAL_PATH="$folder/store" GRAPH_DATA_CACHE_DIR="$folder/cache" GRAPH_AUTH_TOKEN_FILE="$folder/auth-token"
export GRAPH_BOLT_ADDR="127.0.0.1:$port" GRAPH_ADVERTISED_BOLT_ADDR="127.0.0.1:$port"
export GRAPH_HTTP_ADDR="127.0.0.1:${VIGENCIA_HYDRADB_HTTP_PORT:-8443}" GRAPH_ADMIN_ADDR="127.0.0.1:0"
export GRAPH_USAGE_REPORT_ENABLED=false
exec graph-node
