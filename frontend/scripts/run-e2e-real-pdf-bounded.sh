#!/usr/bin/env bash
set -euo pipefail

export TEST_TIMEOUT_SECONDS="240s"
export TEST_NODE_HEAP_MAX_MB="1024"
export TEST_PLAYWRIGHT_PROJECTS="chromium"
export PLAYWRIGHT_ARTIFACT_SUFFIX="real-pdf"

exec bash scripts/run-e2e-file-bounded.sh \
  tests/transient-highlight-lifecycle.spec.ts \
  tests/transient-highlight-pointer.spec.ts \
  tests/pdf-dark-mode.spec.ts \
  tests/pdf-annotation-persistence.spec.ts
