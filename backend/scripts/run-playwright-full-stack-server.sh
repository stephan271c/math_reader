#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: run-playwright-full-stack-server.sh <api-port> <frontend-port>" >&2
  exit 2
fi

server_port="$1"
frontend_port="$2"
runtime_dir=".runtime/playwright-full-stack"
mkdir -p "$runtime_dir"

export DATABASE_URL="sqlite+aiosqlite:///./$runtime_dir/database.sqlite3"
export SYNC_DATABASE_URL="sqlite:///./$runtime_dir/database.sqlite3"
export FRONTEND_PORT="$frontend_port"
export OCR_ENABLED="false"
export OCR_MANAGE_CONTAINER="false"
export OCR_AUTO_PROCESS_ON_UPLOAD="false"
export LLM_USAGE_LOGGING_ENABLED="false"
export MATH_READER_CONFIG_PATH="$runtime_dir/config.json"
export MATH_READER_OCR_BOOT_PREFERENCE='{"provider":"glmocr"}'

source .venv/bin/activate
exec uv run python -m tests.e2e.full_stack_server --port "$server_port"
