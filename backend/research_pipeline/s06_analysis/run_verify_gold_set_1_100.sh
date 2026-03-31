#!/usr/bin/env bash
set -euo pipefail

source .venv/bin/activate
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"

uv run python -m backend.statement_verifier \
  --all \
  --data-dir data/1-100 \
  --processed-dir processed_output/1-100 \
  --accept-covered \
  --reorder-recovery \
  --min-partial 75 \
  "$@"
