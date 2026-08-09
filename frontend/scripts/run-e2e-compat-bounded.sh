#!/usr/bin/env bash
set -euo pipefail

export TEST_TIMEOUT_SECONDS="480s"
export TEST_NODE_HEAP_MAX_MB="1024"
export TEST_PLAYWRIGHT_PROJECTS="firefox,webkit"
export PLAYWRIGHT_ARTIFACT_SUFFIX="compat"

exec bash scripts/run-e2e-file-bounded.sh tests --grep @compat
