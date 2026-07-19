#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v uv >/dev/null 2>&1; then
  printf '[dev] Missing required command: uv\n' >&2
  exit 1
fi

cd "$ROOT/backend"
exec uv run python -m app.local_dev "$@"
