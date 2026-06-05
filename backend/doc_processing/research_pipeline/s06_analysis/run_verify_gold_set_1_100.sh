#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

cd "${PROJECT_ROOT}"
source .venv/bin/activate
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"

uv run python -m doc_processing.research_pipeline.s06_analysis.statement_verifier \
  --all \
  --data-dir ../data/1-100 \
  --processed-dir ../processed_output/1-100 \
  --accept-covered \
  --reorder-recovery \
  --min-partial 75 \
  "$@"
