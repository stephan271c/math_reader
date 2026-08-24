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
  domain|component)
    marker="$tier and not postgres and not postgres_concurrency and not network and not slow and not toolchain and not research and not migration"
    ;;
  slow|toolchain|research)
    marker="$tier and not postgres and not postgres_concurrency and not migration and not network"
    ;;
  postgres|postgres_concurrency|migration)
    if [ -z "${POSTGRES_TEST_DATABASE_URL:-}" ]; then
      echo "POSTGRES_TEST_DATABASE_URL must be set for the $tier lane." >&2
      exit 2
    fi
    marker="$tier"
    ;;
  network)
    if [ "${ALLOW_EXTERNAL_NETWORK_TESTS:-}" != "1" ]; then
      echo "Set ALLOW_EXTERNAL_NETWORK_TESTS=1 for the network lane." >&2
      exit 2
    fi
    marker="network"
    ;;
  all-local)
    marker="not postgres and not postgres_concurrency and not network and not slow and not toolchain and not research and not migration"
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
require_timeout="${TEST_REQUIRE_AGGREGATE_TIMEOUT:-0}"
require_memory_bound="${TEST_REQUIRE_MEMORY_BOUND:-0}"
external_memory_bound="${TEST_EXTERNAL_MEMORY_BOUND:-}"

case "$workers" in
  1) worker_args=() ;;
  2|3|4) worker_args=(-n "$workers") ;;
  *)
    echo "TEST_PYTEST_WORKERS must be between 1 and 4." >&2
    exit 2
    ;;
esac

if [[ "$tier" =~ ^(postgres|postgres_concurrency|migration)$ ]] && [ "$workers" != "1" ]; then
  echo "The $tier lane is serial until per-worker isolation is proven." >&2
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

if [[ "$tier" =~ ^(postgres|postgres_concurrency|migration)$ ]]; then
  if ! uv run --no-sync python -m tests.postgres_support; then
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
  if [ "$require_timeout" = "1" ]; then
    echo "GNU timeout is required for this bounded test lane." >&2
    exit 2
  fi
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

if [ -n "$external_memory_bound" ]; then
  if [ "$external_memory_bound" != "github-hosted" ] ||
    [ "${GITHUB_ACTIONS:-}" != "true" ] ||
    [ "${RUNNER_ENVIRONMENT:-}" != "github-hosted" ]; then
    echo "The declared external memory bound is not a verified GitHub-hosted runner." >&2
    exit 2
  fi
  memory_total_kib="$(awk '/^MemTotal:/ { print $2 }' /proc/meminfo)"
  if ! [[ "$memory_total_kib" =~ ^[1-9][0-9]*$ ]]; then
    echo "The GitHub-hosted runner memory allocation could not be verified." >&2
    exit 2
  fi
  echo "Using the GitHub-hosted VM allocation (${memory_total_kib} KiB) as the external memory bound." >&2
  exec "${run_command[@]}"
fi

if [ "$require_memory_bound" = "1" ]; then
  echo "A cgroup or verified external memory bound is required for this test lane." >&2
  exit 2
fi

echo "Warning: user systemd is unavailable; the cgroup memory limit is inactive." >&2
exec "${run_command[@]}"
