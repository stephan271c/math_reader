#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "Usage: bash scripts/run-tests-raw.sh <pytest paths/options>" >&2
  exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
backend_root="$(cd "$script_dir/.." && pwd)"
cd "$backend_root"

if [ ! -f .venv/bin/activate ]; then
  echo "Backend .venv is missing; run uv sync before the test lane." >&2
  exit 2
fi
source .venv/bin/activate

echo "Warning: raw pytest debugging has no aggregate timeout or memory bound." >&2
exec uv run --no-sync pytest "$@"
