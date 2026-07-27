#!/usr/bin/env bash
set -euo pipefail

export TEST_TIMEOUT_SECONDS="${TEST_TIMEOUT_SECONDS:-600s}"
export TEST_MEMORY_MAX="${TEST_MEMORY_MAX:-4G}"
export TEST_NODE_HEAP_MAX_MB="${TEST_NODE_HEAP_MAX_MB:-1536}"
exec bash scripts/run-e2e-file-bounded.sh tests
