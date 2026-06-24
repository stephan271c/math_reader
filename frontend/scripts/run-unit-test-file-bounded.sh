#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "Usage: pnpm test:unit:file:bounded -- <test-file> [more test files]" >&2
  exit 2
fi

timeout_seconds="${TEST_TIMEOUT_SECONDS:-120s}"
kill_after="${TEST_KILL_AFTER:-10s}"
memory_max="${TEST_MEMORY_MAX:-4G}"
memory_swap_max="${TEST_MEMORY_SWAP_MAX:-1G}"

run_command=(node --test --test-concurrency=1 --import tsx "$@")

if command -v timeout >/dev/null 2>&1; then
  run_command=(timeout --kill-after="$kill_after" "$timeout_seconds" "${run_command[@]}")
fi

if command -v systemd-run >/dev/null 2>&1 &&
  systemctl --user show-environment >/dev/null 2>&1; then
  exec systemd-run \
    --user \
    --scope \
    -p "MemoryMax=$memory_max" \
    -p "MemorySwapMax=$memory_swap_max" \
    "${run_command[@]}"
fi

exec "${run_command[@]}"
