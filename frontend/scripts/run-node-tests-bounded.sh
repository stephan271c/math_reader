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

echo "Warning: user systemd is unavailable; the cgroup memory limit is inactive." >&2
exec "${run_command[@]}"
