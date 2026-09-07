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

if [ -z "${POSTGRES_TEST_DATABASE_URL:-}" ]; then
  echo "POSTGRES_TEST_DATABASE_URL must be set for the production-stack browser server." >&2
  exit 2
fi

export DATABASE_URL="$POSTGRES_TEST_DATABASE_URL"
export SYNC_DATABASE_URL="${POSTGRES_TEST_DATABASE_URL/postgresql+asyncpg/postgresql+psycopg}"
export FRONTEND_PORT="$frontend_port"
export OCR_ENABLED="false"
export OCR_MANAGE_CONTAINER="false"
export OCR_AUTO_PROCESS_ON_UPLOAD="false"
export LLM_USAGE_LOGGING_ENABLED="false"
export LLM_API_KEY="playwright-echo-key"
export LLM_MODEL="playwright-echo"
export LLM_PROVIDER="openai"
export MATH_READER_CONFIG_PATH="$runtime_dir/config.json"
export MATH_READER_OCR_BOOT_PREFERENCE='{"provider":"glmocr"}'
export MATH_READER_VECTOR_EMBEDDING_BOOT_PREFERENCE='{"device":"cpu"}'

source .venv/bin/activate
export LLM_SECRET_ENCRYPTION_KEY="$(uv run python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())')"
exec uv run python -m tests.e2e.full_stack_server --port "$server_port"
