#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "At least one test file is required." >&2
  exit 2
fi

timeout_seconds="${TEST_TIMEOUT_SECONDS:-600s}"
kill_after="${TEST_KILL_AFTER:-5s}"
memory_max="${TEST_MEMORY_MAX:-2G}"
memory_swap_max="${TEST_MEMORY_SWAP_MAX:-0}"
test_timeout_ms="${TEST_CASE_TIMEOUT_MS:-15000}"
node_heap_max_mb="${TEST_NODE_HEAP_MAX_MB:-1536}"
node_options="${NODE_OPTIONS:+$NODE_OPTIONS }--max-old-space-size=$node_heap_max_mb"
require_timeout="${TEST_REQUIRE_AGGREGATE_TIMEOUT:-0}"
require_memory_bound="${TEST_REQUIRE_MEMORY_BOUND:-0}"
external_memory_bound="${TEST_EXTERNAL_MEMORY_BOUND:-}"

run_command=(
  env "NODE_OPTIONS=$node_options"
  node
  --test
  --test-concurrency=1
  "--test-timeout=$test_timeout_ms"
  --import tsx
  --import ./src/test/fetch-guard.ts
  "$@"
)

if command -v timeout >/dev/null 2>&1; then
  run_command=(timeout --preserve-status --kill-after="$kill_after" "$timeout_seconds" "${run_command[@]}")
else
  if [ "$require_timeout" = "1" ]; then
    echo "GNU timeout is required for this bounded unit-test lane." >&2
    exit 2
  fi
  echo "Warning: GNU timeout is unavailable; only the per-test timeout is active." >&2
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
  echo "A cgroup or verified external memory bound is required for this unit-test lane." >&2
  exit 2
fi

echo "Warning: user systemd is unavailable; the cgroup memory limit is inactive." >&2
exec "${run_command[@]}"
