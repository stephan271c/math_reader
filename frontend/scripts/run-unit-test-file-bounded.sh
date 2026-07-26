#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "Usage: pnpm test:unit:file:bounded -- <test-file> [more test files]" >&2
  exit 2
fi

export TEST_TIMEOUT_SECONDS="${TEST_TIMEOUT_SECONDS:-60s}"
export TEST_MEMORY_MAX="${TEST_MEMORY_MAX:-1G}"
export TEST_CASE_TIMEOUT_MS="${TEST_CASE_TIMEOUT_MS:-10000}"
export TEST_NODE_HEAP_MAX_MB="${TEST_NODE_HEAP_MAX_MB:-512}"
exec bash scripts/run-node-tests-bounded.sh "$@"
