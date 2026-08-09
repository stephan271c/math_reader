#!/usr/bin/env bash
set -euo pipefail

export TEST_TIMEOUT_SECONDS="420s"
export TEST_NODE_HEAP_MAX_MB="1536"
export TEST_PLAYWRIGHT_CONFIG="playwright.production.config.ts"
export TEST_PLAYWRIGHT_PROJECTS="chromium"
export PLAYWRIGHT_ARTIFACT_SUFFIX="production"

exec bash scripts/run-e2e-file-bounded.sh tests/production-full-stack.spec.ts
