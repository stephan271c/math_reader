#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "Usage: bash scripts/run-tests-bounded.sh <tier> [pytest paths/options]" >&2
  exit 2
fi

tier="$1"
shift

case "$tier" in
  fast)
    marker="fast"
    ;;
  domain|sqlite)
    marker="$tier and not postgres and not network and not slow and not toolchain and not research and not migration"
    ;;
  migration|slow|toolchain|research)
    marker="$tier and not postgres and not network"
    ;;
  postgres)
    if [ -z "${POSTGRES_TEST_DATABASE_URL:-}" ]; then
      echo "POSTGRES_TEST_DATABASE_URL must be set for the postgres lane." >&2
      exit 2
    fi
    marker="postgres"
    ;;
  network)
    if [ "${ALLOW_EXTERNAL_NETWORK_TESTS:-}" != "1" ]; then
      echo "Set ALLOW_EXTERNAL_NETWORK_TESTS=1 for the network lane." >&2
      exit 2
    fi
    marker="network"
    ;;
  all-local)
    marker="not postgres and not network and not slow and not toolchain and not research and not migration"
    ;;
  *)
    echo "Unknown tier: $tier" >&2
    exit 2
    ;;
esac

case "$tier" in
  research|toolchain|slow)
    default_timeout="1200s"
    default_memory="4G"
    ;;
  *)
    default_timeout="600s"
    default_memory="2G"
    ;;
esac

timeout_seconds="${TEST_TIMEOUT_SECONDS:-$default_timeout}"
kill_after="${TEST_KILL_AFTER:-10s}"
memory_max="${TEST_MEMORY_MAX:-$default_memory}"
memory_swap_max="${TEST_MEMORY_SWAP_MAX:-0}"
workers="${TEST_PYTEST_WORKERS:-1}"

case "$workers" in
  1) worker_args=() ;;
  2|3|4) worker_args=(-n "$workers") ;;
  *)
    echo "TEST_PYTEST_WORKERS must be between 1 and 4." >&2
    exit 2
    ;;
esac

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
backend_root="$(cd "$script_dir/.." && pwd)"
cd "$backend_root"

if [ ! -f .venv/bin/activate ]; then
  echo "Backend .venv is missing; run uv sync before the test lane." >&2
  exit 2
fi
source .venv/bin/activate

if [ "$tier" = "postgres" ]; then
  if ! uv run --no-sync python -c "import os; from sqlalchemy import create_engine; from sqlalchemy.engine import make_url; url = make_url(os.environ['POSTGRES_TEST_DATABASE_URL']).set(drivername='postgresql+psycopg'); engine = create_engine(url, connect_args={'connect_timeout': 3}); connection = engine.connect(); connection.exec_driver_sql('SELECT 1'); connection.close(); engine.dispose()" >/dev/null 2>&1; then
    echo "The configured PostgreSQL test service is unavailable." >&2
    exit 1
  fi
fi

run_command=(
  uv run --no-sync pytest
  -q
  -m "$marker"
  "${worker_args[@]}"
  --durations=20
  "$@"
)

if command -v timeout >/dev/null 2>&1; then
  run_command=(timeout --preserve-status --kill-after="$kill_after" "$timeout_seconds" "${run_command[@]}")
else
  echo "Warning: GNU timeout is unavailable; pytest per-test timeouts remain active." >&2
fi

if command -v systemd-run >/dev/null 2>&1 &&
  systemctl --user show-environment >/dev/null 2>&1; then
  exec systemd-run \
    --user \
    --scope \
    --quiet \
    -p "MemoryMax=$memory_max" \
    -p "MemorySwapMax=$memory_swap_max" \
    "${run_command[@]}"
fi

echo "Warning: user systemd is unavailable; the cgroup memory limit is inactive." >&2
exec "${run_command[@]}"
