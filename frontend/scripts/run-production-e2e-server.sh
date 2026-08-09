#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "Usage: run-production-e2e-server.sh <host> <port> <api-origin>" >&2
  exit 2
fi

host="$1"
port="$2"
api_origin="$3"

export NEXT_PUBLIC_API_URL="$api_origin"
export INITIAL_WORKSPACE_API_URL_ALLOWLIST="$api_origin"

pnpm build --webpack
exec pnpm exec next start --hostname "$host" --port "$port"
