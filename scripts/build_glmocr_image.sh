#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

docker build \
  -t math-reader-glmocr \
  -f "${REPO_ROOT}/backend/ocr_runtime/Dockerfile" \
  "${REPO_ROOT}/backend/ocr_runtime"
