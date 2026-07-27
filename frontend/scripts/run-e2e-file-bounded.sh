#!/usr/bin/env bash
set -euo pipefail

if [ "${1:-}" = "--" ]; then
  shift
fi

if [ "$#" -eq 0 ]; then
  echo "Usage: pnpm test:e2e:file:bounded -- <spec-file> [Playwright options]" >&2
  exit 2
fi

timeout_seconds="${TEST_TIMEOUT_SECONDS:-240s}"
kill_after="${TEST_KILL_AFTER:-10s}"
memory_max="${TEST_MEMORY_MAX:-3G}"
memory_swap_max="${TEST_MEMORY_SWAP_MAX:-0}"
node_heap_max_mb="${TEST_NODE_HEAP_MAX_MB:-1024}"
node_options="${NODE_OPTIONS:+$NODE_OPTIONS }--max-old-space-size=$node_heap_max_mb"

run_command=(
  env
  "NODE_OPTIONS=$node_options"
  "PLAYWRIGHT_HTML_OPEN=never"
  pnpm exec playwright test
  --project=chromium
  --workers=1
  "$@"
)

if command -v timeout >/dev/null 2>&1; then
  run_command=(timeout --preserve-status --kill-after="$kill_after" "$timeout_seconds" "${run_command[@]}")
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
